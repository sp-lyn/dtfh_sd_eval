from pathlib import Path
from typing import Annotated

import questionary
import typer

from analysis import (
    GRADE_LABELS,
    evaluate,
    generate_comprehensive_pdf_report,
    scorecard,
    unnamed_column_warning,
)
from io_processing import MIN_SAMPLES, process_uploaded_files, upload_files

app = typer.Typer(
    help="Synthetic vs real data evaluation and PDF report generator.",
)


def fail(message):
    """Print an error message and exit with a non-zero status."""
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def echo_results(results):
    """Print the overall grades and the headline metrics."""
    typer.echo("\nSummary")
    for aspect in ("utility", "privacy"):
        level = results["overall"][aspect]
        typer.echo(f"  Overall {aspect}: {GRADE_LABELS[level] if level else 'n/a'}")
    for aspect, metric, value, level in scorecard(results):
        typer.echo(f"  [{aspect}] {metric}: {value} ({GRADE_LABELS[level]})")

    ad = results["attribute_disclosure"]
    if ad:
        typer.echo("\nAttribute disclosure")
        typer.echo(f"  QID columns: {', '.join(ad['qid_cols'])}")
        binned = " (binned into quantiles)" if ad["binned"] else ""
        typer.echo(f"  Sensitive attribute: {ad['sensitive']}{binned}")
        typer.echo(f"  AUC member: {ad['auc_member']:.4f}")
        typer.echo(f"  AUC non-member: {ad['auc_nonmember']:.4f}")
        typer.echo(
            f"  Relative vulnerability: {ad['relative_vulnerability']:.4f} "
            f"({GRADE_LABELS[ad['grade']]})"
        )

    skipped = results["attribute_disclosure_skipped"]
    if skipped:
        typer.secho(
            f"\nWarning: Attribute Disclosure Analysis skipped: {skipped['reason']}. "
            "The rest of the report is unaffected.",
            fg=typer.colors.YELLOW,
            err=True,
        )


def check_not_excluded(exclude_columns, **selected):
    """Raise if a column is both excluded and selected for an analysis."""
    for option, columns in selected.items():
        clash = [c for c in columns or [] if c in (exclude_columns or [])]
        if clash:
            raise typer.BadParameter(
                f"Column(s) {', '.join(clash)} given with both --exclude-col and {option}."
            )


def run_analysis(
    df_orig,
    df_syn,
    sensitive_columns,
    qid_cols,
    ad_sensitive_column,
    output,
    excluded_columns=None,
):
    """Compute all metrics, print the summary and write the PDF report."""
    warning = unnamed_column_warning(df_orig.columns)
    if warning:
        typer.secho(f"Warning: {warning}", fg=typer.colors.YELLOW, err=True)

    try:
        results = evaluate(
            df_orig,
            df_syn,
            sensitive_columns=sensitive_columns,
            qid_cols=qid_cols,
            ad_sensitive_column=ad_sensitive_column,
        )
    except ValueError as e:
        fail(str(e))

    echo_results(results)

    buffer = generate_comprehensive_pdf_report(
        df_orig, df_syn, results, excluded_columns=excluded_columns
    )
    with output.open("wb") as f:
        f.write(buffer.getvalue())


@app.command()
def run(
    original_file: Annotated[
        Path,
        typer.Argument(
            help="Path to original/real dataset (CSV).",
        ),
    ],
    synthetic_file: Annotated[
        Path,
        typer.Argument(
            help="Path to synthetic dataset (CSV).",
        ),
    ],
    n_samples: Annotated[
        int | None,
        typer.Option(
            help=(
                "Number of rows to sample from each dataset. "
                "Default: min(10,000, rows_in_original, rows_in_synthetic). "
                "Capped by the smaller dataset."
            ),
        ),
    ] = None,
    n_features: Annotated[
        int | None,
        typer.Option(
            help=(
                "Number of columns (features) to include. "
                "Default: min(20, shared_column_count). "
                "Columns are prioritised as: all numeric columns first, then categorical."
            ),
        ),
    ] = None,
    exclude_col: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude-col",
            help=(
                "Column to leave out of the analysis, such as a row index or an ID "
                "(repeat option for specifying multiple columns). "
                "Default: None (all columns are analysed)."
            ),
        ),
    ] = None,
    sensitive_col: Annotated[
        list[str] | None,
        typer.Option(
            "--sensitive-col",
            help=(
                "Sensitive column for k-anonymity (repeat option for specifying multiple columns). "
                "Default: None (k-anonymity analysis will be skipped)."
            ),
        ),
    ] = None,
    qid_col: Annotated[
        list[str] | None,
        typer.Option(
            "--qid-col",
            help=(
                "Quasi-identifier column for Attribute Disclosure Analysis (repeat option for specifying multiple columns). "
                "Default: None (Attribute Disclosure Analysis will be skipped)."
            ),
        ),
    ] = None,
    ad_sensitive_col: Annotated[
        str | None,
        typer.Option(
            "--ad-sensitive-col",
            help=(
                "Sensitive attribute for Attribute Disclosure Analysis. "
                "Default: None (Attribute Disclosure Analysis will be skipped)."
            ),
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output PDF filename.",
        ),
    ] = Path("report.pdf"),
):
    """
    Non-interactive run: all options supplied via CLI flags.
    """

    typer.echo(f"original_file = {original_file}")
    typer.echo(f"synthetic_file = {synthetic_file}")
    typer.echo(f"n_samples = {n_samples}")
    typer.echo(f"n_features = {n_features}")
    typer.echo(f"exclude_col = {exclude_col}")
    typer.echo(f"sensitive_col = {sensitive_col}")
    typer.echo(f"qid_col = {qid_col}")
    typer.echo(f"ad_sensitive_col = {ad_sensitive_col}")
    typer.echo(f"output = {output}")

    # 1) Get defaults and constraints from upload_files
    try:
        data = upload_files(str(original_file), str(synthetic_file), exclude_col)
    except ValueError as e:
        fail(str(e))

    # Derive n_samples / n_features if not explicitly provided
    if n_samples is None:
        n_samples = int(data["default_samples"])
    if n_features is None:
        n_features = int(data["default_features"])

    max_samples = int(data["max_samples"])
    max_features = int(data["max_features"])

    # Validation
    if not (MIN_SAMPLES <= n_samples <= max_samples):
        raise typer.BadParameter(
            f"n_samples must be between {MIN_SAMPLES} and {max_samples}, got {n_samples}"
        )

    if not (2 <= n_features <= max_features):
        raise typer.BadParameter(
            f"n_features must be between 2 and {max_features}, got {n_features}"
        )

    if sensitive_col is None:
        typer.echo(
            "k-anonymity analysis requires --sensitive-col (repeat option "
            "for multiple column specification). Since this is not provided, "
            "k-anonymity analysis will be omitted."
        )

    # XOR: True if exactly one of them is provided
    if (qid_col is None) ^ (ad_sensitive_col is None):
        raise typer.BadParameter(
            "Attribute Disclosure Analysis requires both --qid-col "
            "(repeat option for multiple column specification) and "
            "--ad-sensitive-col. Provide both options or omit both."
        )

    if qid_col is not None and ad_sensitive_col in qid_col:
        raise typer.BadParameter(
            f"--ad-sensitive-col '{ad_sensitive_col}' cannot also be a --qid-col."
        )

    check_not_excluded(
        exclude_col,
        **{
            "--sensitive-col": sensitive_col,
            "--qid-col": qid_col,
            "--ad-sensitive-col": [ad_sensitive_col] if ad_sensitive_col else None,
        },
    )

    # 2) Process files
    try:
        df_orig, df_syn = process_uploaded_files(
            str(original_file), str(synthetic_file), n_samples, n_features, exclude_col
        )
    except ValueError as e:
        fail(str(e))

    # 3) Validate column names given in CLI
    columns = df_orig.columns.tolist()
    if sensitive_col is not None:
        missing_sensitive = set(sensitive_col) - set(columns)
        if missing_sensitive:
            raise typer.BadParameter(
                f"Sensitive columns not found: {missing_sensitive}. Available: {columns}"
            )

    if (qid_col is not None) and (ad_sensitive_col is not None):
        missing_qid = set(qid_col) - set(columns)
        if ad_sensitive_col not in columns:
            raise typer.BadParameter(
                f"ad_sensitive_col '{ad_sensitive_col}' not found in columns: {columns}"
            )
        if missing_qid:
            raise typer.BadParameter(
                f"QID columns not found: {missing_qid}. Available: {columns}"
            )
    else:
        typer.echo(
            "Attribute disclosure analysis requires --qid-col (repeat option "
            "for multiple column specification) and --ad-sensitive-col. Since "
            "these are not provided, this analysis will be omitted."
        )

    # 4) Compute metrics and generate PDF
    run_analysis(
        df_orig,
        df_syn,
        sensitive_col,
        qid_col,
        ad_sensitive_col,
        output,
        excluded_columns=exclude_col,
    )

    typer.echo(f"PDF report written to: {output}")


@app.command()
def interactive(
    original_file: Annotated[
        Path,
        typer.Argument(
            help="Path to original/real dataset (CSV).",
        ),
    ],
    synthetic_file: Annotated[
        Path,
        typer.Argument(
            help="Path to synthetic dataset (CSV).",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output PDF filename.",
        ),
    ] = Path("report.pdf"),
):
    """
    Interactive run: prompts for n_samples, n_features, and optional
    k-anonymity / Attribute Disclosure Analysis column selections.
    """

    # 1) Get defaults and constraints from upload_files
    try:
        data = upload_files(str(original_file), str(synthetic_file))
    except ValueError as e:
        fail(str(e))

    # Optionally leave columns out of the analysis (such as a row index or an ID)
    exclude_columns = None
    exclude = questionary.confirm(
        "Exclude any columns from the analysis (for example a row index or an ID)?",
        default=False,
    ).ask()
    if exclude is None:
        raise typer.Abort()
    if exclude:
        exclude_columns = questionary.checkbox(
            "Select columns to EXCLUDE (space to toggle, enter to confirm):",
            choices=data["columns"],
        ).ask()
        if exclude_columns is None:
            raise typer.Abort()
        exclude_columns = exclude_columns or None
        if exclude_columns:
            try:
                data = upload_files(
                    str(original_file), str(synthetic_file), exclude_columns
                )
            except ValueError as e:
                fail(str(e))

    default_samples = int(data["default_samples"])
    default_features = int(data["default_features"])
    max_samples = int(data["max_samples"])
    max_features = int(data["max_features"])

    typer.echo(f"Default n_samples = {default_samples} (max {max_samples})")
    typer.echo(f"Default n_features = {default_features} (max {max_features})")

    # Prompt for n_samples with default
    n_samples_str = questionary.text(
        f"Number of samples? ({MIN_SAMPLES}–{max_samples}, default {default_samples})",
        default=str(default_samples),
    ).ask()
    if n_samples_str is None:
        raise typer.Abort()
    n_samples = int(n_samples_str)

    # Prompt for n_features with default
    n_features_str = questionary.text(
        f"Number of features? (2–{max_features}, default {default_features})",
        default=str(default_features),
    ).ask()
    if n_features_str is None:
        raise typer.Abort()
    n_features = int(n_features_str)

    # Validation (same as batch mode)
    if not (MIN_SAMPLES <= n_samples <= max_samples):
        raise typer.BadParameter(
            f"n_samples must be between {MIN_SAMPLES} and {max_samples}, got {n_samples}"
        )
    if not (2 <= n_features <= max_features):
        raise typer.BadParameter(
            f"n_features must be between 2 and {max_features}, got {n_features}"
        )

    # 2) Process files
    try:
        df_orig, df_syn = process_uploaded_files(
            str(original_file),
            str(synthetic_file),
            n_samples,
            n_features,
            exclude_columns,
        )
    except ValueError as e:
        fail(str(e))

    columns = df_orig.columns.tolist()
    # typer.echo("\nDetected columns:")
    # for i, col in enumerate(columns):
    #     typer.echo(f"  [{i}] {col}")

    # 3) Interactive column selections

    # --- k-anonymity (SENSITIVE columns) ---
    sensitive_columns = questionary.checkbox(
        "Select SENSITIVE columns for k-anonymity "
        "(space to toggle, enter to confirm). Leave empty to skip k-anonymity:",
        choices=columns,
    ).ask()
    if sensitive_columns is None:
        raise typer.Abort()

    if not sensitive_columns:
        typer.echo(
            "k-anonymity analysis requires --sensitive-col (repeat option "
            "for multiple column specification). Since this is not provided, "
            "k-anonymity analysis will be omitted."
        )

    # --- Attribute Disclosure Analysis (QID + sensitive attribute) ---
    run_ad = questionary.confirm(
        "Run Attribute Disclosure Analysis (requires QID columns and a single sensitive attribute column)?",
        default=False,
    ).ask()
    if run_ad is None:
        raise typer.Abort()

    qid_cols = None
    ad_sensitive_column = None

    if run_ad:
        qid_cols = questionary.checkbox(
            "Select QID columns for Attribute Disclosure Analysis "
            "(space to toggle, enter to confirm). Leave empty to skip:",
            choices=columns,
        ).ask()
        if qid_cols is None:
            raise typer.Abort()

        if not qid_cols:
            typer.echo(
                "Attribute disclosure analysis requires --qid-col "
                "(repeat option for multiple column specification) and "
                "--ad-sensitive-col. Since QID columns are not provided, "
                "this analysis will be omitted."
            )
            qid_cols = None
            ad_sensitive_column = None
        elif len(qid_cols) == len(columns):
            fail(
                "Attribute Disclosure Analysis needs a sensitive attribute column "
                "that is not a QID column, but all columns were selected as QIDs."
            )
        else:
            # The sensitive attribute cannot also be a quasi-identifier
            ad_sensitive_column = questionary.select(
                "Select a single column for Attribute Disclosure Analysis (sensitive attribute):",
                choices=[c for c in columns if c not in qid_cols],
            ).ask()
            if ad_sensitive_column is None:
                raise typer.Abort()

            # Logical consistency check (mirrors batch behaviour, though UI guarantees this)
            missing_qid = set(qid_cols) - set(columns)
            if ad_sensitive_column not in columns or missing_qid:
                raise typer.BadParameter(
                    "Attribute Disclosure Analysis requires both --qid-col "
                    "(repeat option for multiple column specification) and "
                    "--ad-sensitive-col. Provide both options or omit both."
                )
    else:
        typer.echo(
            "Attribute disclosure analysis requires --qid-col (repeat option "
            "for multiple column specification) and --ad-sensitive-col. Since "
            "these are not provided, this analysis will be omitted."
        )

    # 4) Compute metrics and generate PDF
    run_analysis(
        df_orig,
        df_syn,
        sensitive_columns or None,
        qid_cols,
        ad_sensitive_column,
        output,
        excluded_columns=exclude_columns,
    )

    typer.echo(f"\nPDF report written to: {output}")


if __name__ == "__main__":
    app()

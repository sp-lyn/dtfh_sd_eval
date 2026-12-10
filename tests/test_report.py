"""End-to-end tests: these render Plotly figures with kaleido (needs Chrome) and are slower."""

import pandas as pd
from typer.testing import CliRunner

import cli
from analysis import evaluate, generate_comprehensive_pdf_report
from cli import app

runner = CliRunner()


def test_pdf_report(prepared_frames):
    real, syn = prepared_frames
    cols = list(real.columns)
    results = evaluate(
        real,
        syn,
        sensitive_columns=cols[:2],
        qid_cols=cols[:2],
        ad_sensitive_column=cols[4],
    )
    pdf = generate_comprehensive_pdf_report(real, syn, results).getvalue()
    assert pdf.startswith(b"%PDF")
    assert pdf.count(b"/Type /Page") > 5


def test_cli_run_with_attribute_disclosure(csv_files, tmp_path):
    real_path, syn_path = csv_files
    output = tmp_path / "report.pdf"
    result = runner.invoke(
        app,
        [
            "run", str(real_path), str(syn_path),
            "--n-samples", "200",
            "--sensitive-col", "sex",
            "--qid-col", "age", "--qid-col", "sex",
            "--ad-sensitive-col", "systolic",
            "--output", str(output),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Relative vulnerability" in result.output
    assert "Overall privacy" in result.output
    assert output.read_bytes().startswith(b"%PDF")


def test_cli_skips_attribute_disclosure_that_cannot_be_computed(csv_files, tmp_path):
    real_path, syn_path = csv_files
    pd.read_csv(real_path).assign(hdl=0.0).to_csv(real_path, index=False)
    output = tmp_path / "report.pdf"
    result = runner.invoke(
        app,
        [
            "run", str(real_path), str(syn_path),
            "--qid-col", "age", "--ad-sensitive-col", "hdl",
            "--output", str(output),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Attribute Disclosure Analysis skipped" in result.output
    assert "constant in the original" in result.output
    assert output.read_bytes().startswith(b"%PDF")


def test_cli_rejects_sensitive_column_as_qid(csv_files, tmp_path):
    real_path, syn_path = csv_files
    result = runner.invoke(
        app,
        [
            "run", str(real_path), str(syn_path),
            "--qid-col", "age", "--ad-sensitive-col", "age",
            "--output", str(tmp_path / "r.pdf"),
        ],
    )  # fmt: skip
    assert result.exit_code != 0
    assert "cannot also be" in result.output


def test_cli_reports_missing_synthetic_columns(csv_files, tmp_path):
    real_path, syn_path = csv_files
    pd.read_csv(syn_path).drop(columns=["hdl"]).to_csv(syn_path, index=False)
    result = runner.invoke(app, ["run", str(real_path), str(syn_path)])
    assert result.exit_code == 1
    assert "missing 1 column" in result.output


def _with_saved_index(real_path, syn_path):
    """Rewrite both CSV files with their row index, as DataFrame.to_csv() does by default."""
    for path in (real_path, syn_path):
        pd.read_csv(path).to_csv(path)  # header of the index column is empty


def test_cli_warns_about_unnamed_column(csv_files, tmp_path):
    real_path, syn_path = csv_files
    _with_saved_index(real_path, syn_path)
    result = runner.invoke(
        app, ["run", str(real_path), str(syn_path), "-o", str(tmp_path / "r.pdf")]
    )
    assert result.exit_code == 0, result.output
    assert "Warning: Column(s) 'Unnamed: 0' have no header" in result.output


def test_cli_exclude_col_removes_column_and_warning(csv_files, tmp_path):
    real_path, syn_path = csv_files
    _with_saved_index(real_path, syn_path)
    result = runner.invoke(
        app,
        [
            "run", str(real_path), str(syn_path),
            "--exclude-col", "Unnamed: 0",
            "-o", str(tmp_path / "r.pdf"),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "have no header" not in result.output
    assert "Feature distributions (features with KS D < 0.1): " in result.output
    assert "/6 " in result.output  # 6 features analysed, the index left out


def test_cli_rejects_excluded_column_used_in_analysis(csv_files, tmp_path):
    real_path, syn_path = csv_files
    result = runner.invoke(
        app,
        [
            "run", str(real_path), str(syn_path),
            "--exclude-col", "sex", "--sensitive-col", "sex",
            "-o", str(tmp_path / "r.pdf"),
        ],
    )  # fmt: skip
    assert result.exit_code != 0
    assert "given with both --exclude-col and" in result.output


def test_cli_rejects_unknown_excluded_column(csv_files):
    real_path, syn_path = csv_files
    result = runner.invoke(
        app, ["run", str(real_path), str(syn_path), "--exclude-col", "nope"]
    )
    assert result.exit_code == 1
    assert "Columns to exclude not found in the original data: nope" in result.output


class _Answer:
    def __init__(self, value):
        self.value = value

    def ask(self):
        return self.value


def test_interactive_excludes_columns(csv_files, tmp_path, monkeypatch):
    real_path, syn_path = csv_files
    _with_saved_index(real_path, syn_path)
    answers = iter(
        [
            True,  # exclude columns?
            ["Unnamed: 0"],  # columns to exclude
            "200",  # n_samples
            "6",  # n_features (maximum, now that the index is excluded)
            [],  # k-anonymity columns
            False,  # attribute disclosure?
        ]
    )

    class FakeQuestionary:
        def __getattr__(self, name):
            return lambda *args, **kwargs: _Answer(next(answers))

    monkeypatch.setattr(cli, "questionary", FakeQuestionary())
    output = tmp_path / "r.pdf"
    result = runner.invoke(
        app, ["interactive", str(real_path), str(syn_path), "-o", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "Default n_features = 6 (max 6)" in result.output
    assert "have no header" not in result.output
    assert output.read_bytes().startswith(b"%PDF")

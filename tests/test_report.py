"""End-to-end tests: these render Plotly figures with kaleido (needs Chrome) and are slower."""

from typer.testing import CliRunner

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
    import pandas as pd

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
    import pandas as pd

    pd.read_csv(syn_path).drop(columns=["hdl"]).to_csv(syn_path, index=False)
    result = runner.invoke(app, ["run", str(real_path), str(syn_path)])
    assert result.exit_code == 1
    assert "missing 1 column" in result.output

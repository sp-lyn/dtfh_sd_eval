import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

import analysis
from analysis import (
    CONTINUOUS_BINS,
    attribute_disclosure_vulnerability,
    compute_duplicates,
    compute_k_anonymity,
    correlation_difference_summary,
    discriminative_measure,
    evaluate,
    grade,
    membership_disclosure_frel,
    overall_grade,
    scorecard,
)
from visualization import plotly_correlation_heatmap


def test_exact_duplicates_counts_whole_rows():
    real = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]})
    syn = pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": [1.0, 2.0, 2.0]})  # (1,2) mixes rows
    assert compute_duplicates(real, syn) == 2


def test_k_anonymity():
    df = pd.DataFrame({"a": [1, 1, 1, 2, 2], "b": [0, 0, 0, 0, 0]})
    assert compute_k_anonymity(df, ["a"]) == 2
    with pytest.raises(ValueError):
        compute_k_anonymity(df, [])
    with pytest.raises(ValueError):
        compute_k_anonymity(df, ["missing"])


def test_k_anonymity_is_computed_on_synthetic_data():
    real = pd.DataFrame({"a": [1.0] * 10 + [2.0] * 10, "b": np.arange(20.0)})
    syn = pd.DataFrame({"a": [1.0] * 19 + [2.0], "b": np.arange(20.0)})
    results = evaluate(real, syn, sensitive_columns=["a"])
    assert results["k_anonymity"]["k"] == 1  # real data would give 10
    assert results["k_anonymity"]["grade"] == "poor"


def test_correlation_difference_is_difference_of_correlations():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    real = pd.DataFrame(
        {"x": x, "y": x + rng.normal(scale=0.1, size=200), "z": rng.normal(size=200)}
    )
    syn = pd.DataFrame({"x": x, "y": rng.normal(size=200), "z": rng.normal(size=200)})
    results = evaluate(real, syn)
    expected = real.corr() - syn.corr()
    pd.testing.assert_frame_equal(results["correlation"]["difference"], expected)

    # The heatmap shows the matrix it is given, not the correlation of it
    fig = plotly_correlation_heatmap(expected, "diff")
    np.testing.assert_allclose(
        np.array(fig.data[0].z, dtype=float), expected.to_numpy()
    )

    s = results["correlation"]["summary"]
    assert s["n_pairs"] == 3
    assert s["n_large"] >= 1  # the x-y correlation is lost in the synthetic data


def test_correlation_summary_ignores_nan():
    diff = pd.DataFrame(
        [[0.0, np.nan], [np.nan, 0.0]], columns=["a", "b"], index=["a", "b"]
    )
    assert correlation_difference_summary(diff) is None


def test_discriminative_measure(prepared_frames):
    real, syn = prepared_frames
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        disc = discriminative_measure(real, syn)
    assert set(disc["models"]) == {
        "Random Forest",
        "Logistic Regression",
        "Decision Tree",
    }
    assert 0 <= disc["overall_accuracy"] <= 1
    for result in disc["models"].values():
        assert {"Synthetic", "Original", "macro avg"} <= set(result["report"])


def test_membership_disclosure(prepared_frames):
    real, syn = prepared_frames
    mem = membership_disclosure_frel(real, syn)
    assert set(mem) == {"f1_score", "f1_naive", "f_rel"}
    assert mem["f1_naive"] == pytest.approx(2 * 0.5 / 1.5)  # stratified split: p = 0.5


def _ad_frames(n=400, leak=True, continuous=False):
    rng = np.random.default_rng(0)
    q = rng.normal(size=n)
    noise = rng.normal(scale=0.1, size=n)
    target = (q + noise) * 10 if continuous else (q > 0).astype(float) + (q > 1)
    real = pd.DataFrame({"q": q, "other": rng.normal(size=n), "s": target})
    syn = real.copy() if leak else real.assign(s=rng.permutation(target))
    return real, syn


def test_attribute_disclosure_detects_leak_categorical():
    real, syn = _ad_frames(leak=True)
    res = attribute_disclosure_vulnerability(real, syn, ["q"], "s")
    assert res["n_classes"] == 3 and not res["binned"]
    assert res["auc_member"] > 0.9
    assert abs(res["auc_nonmember"] - 0.5) < 0.1
    assert res["relative_vulnerability"] > 0.3


def test_attribute_disclosure_no_signal():
    real, syn = _ad_frames(leak=False)
    res = attribute_disclosure_vulnerability(real, syn, ["q"], "s")
    assert abs(res["relative_vulnerability"]) < 0.15


def test_attribute_disclosure_continuous_target_is_binned():
    real, syn = _ad_frames(continuous=True)
    res = attribute_disclosure_vulnerability(real, syn, ["q", "other"], "s")
    assert res["binned"] and res["n_classes"] == CONTINUOUS_BINS
    assert res["relative_vulnerability"] > 0.3


def test_attribute_disclosure_is_deterministic():
    real, syn = _ad_frames(leak=True)
    assert attribute_disclosure_vulnerability(
        real, syn, ["q"], "s"
    ) == attribute_disclosure_vulnerability(real, syn, ["q"], "s")


def test_attribute_disclosure_validation():
    real, syn = _ad_frames()
    with pytest.raises(ValueError):
        attribute_disclosure_vulnerability(real, syn, [], "s")
    with pytest.raises(ValueError):
        attribute_disclosure_vulnerability(real, syn, ["s"], "s")
    with pytest.raises(ValueError, match="Unknown"):
        attribute_disclosure_vulnerability(real, syn, ["q"], "nope")
    with pytest.raises(ValueError, match="constant in the synthetic"):
        attribute_disclosure_vulnerability(real, syn.assign(s=1.0), ["q"], "s")
    with pytest.raises(ValueError, match="constant in the original"):
        attribute_disclosure_vulnerability(real.assign(s=0.0), syn, ["q"], "s")


def test_attribute_disclosure_rejects_continuous_synthetic_values_for_categorical_target():
    real, syn = _ad_frames()  # 3 classes in the original data
    rng = np.random.default_rng(1)
    syn = syn.assign(s=syn["s"] + rng.normal(scale=0.01, size=len(syn)))
    with pytest.raises(ValueError, match="treated as categorical"):
        attribute_disclosure_vulnerability(real, syn, ["q"], "s")


def test_attribute_disclosure_grade_in_evaluate():
    real, syn = _ad_frames(leak=True)
    results = evaluate(real, syn, qid_cols=["q"], ad_sensitive_column="s")
    ad = results["attribute_disclosure"]
    assert ad["grade"] == "poor"
    assert ad["qid_cols"] == ["q"] and ad["sensitive"] == "s"


def test_attribute_disclosure_is_skipped_with_reason_in_evaluate():
    real, syn = _ad_frames()
    results = evaluate(real.assign(s=0.0), syn, qid_cols=["q"], ad_sensitive_column="s")
    assert results["attribute_disclosure"] is None
    skipped = results["attribute_disclosure_skipped"]
    assert skipped["sensitive"] == "s" and skipped["qid_cols"] == ["q"]
    assert "constant in the original" in skipped["reason"]
    # The other analyses still ran, and the skipped metric is not graded
    assert results["overall"]["privacy"] is not None
    assert all(
        "Attribute disclosure" not in metric for _, metric, _, _ in scorecard(results)
    )


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, "good"),
        (0.02, "good"),
        (0.05, "moderate"),
        (0.1, "moderate"),
        (0.11, "poor"),
    ],
)
def test_grade_lower_is_better(value, expected):
    assert grade(value, 0.02, 0.1) == expected


@pytest.mark.parametrize(
    "value, expected", [(5, "good"), (3, "moderate"), (2, "moderate"), (1, "poor")]
)
def test_grade_higher_is_better(value, expected):
    assert grade(value, 5, 2, higher_is_better=True) == expected


def test_overall_grade():
    assert overall_grade([]) is None
    assert overall_grade(["good", "good", "moderate"]) == "good"
    assert overall_grade(["good", "poor", None]) == "moderate"
    assert overall_grade(["poor", "poor", "moderate"]) == "poor"


def test_evaluate_and_scorecard(prepared_frames):
    real, syn = prepared_frames
    cols = list(real.columns)
    results = evaluate(
        real,
        syn,
        sensitive_columns=cols[:2],
        qid_cols=cols[:2],
        ad_sensitive_column=cols[4],
    )
    assert len(results["ks"]["tests"]) == real.shape[1]
    assert results["pca"]["original"].shape == (200, 2)
    assert results["overall"]["utility"] in analysis.GRADE_LABELS
    assert results["overall"]["privacy"] in analysis.GRADE_LABELS
    rows = scorecard(results)
    assert len(rows) == 8
    assert all(level in analysis.GRADE_LABELS for *_, level in rows)


def test_describe_table_has_one_row_per_feature_and_fits_the_page():
    from reportlab.lib.styles import getSampleStyleSheet

    df = pd.DataFrame(
        {
            f"a_rather_long_feature_name_number_{i}": np.arange(10.0) * i
            for i in range(30)
        }
    )
    table = analysis.describe_table(df, getSampleStyleSheet())
    assert len(table._cellvalues) == 31  # header + one row per feature
    assert table._cellvalues[0] == ["Feature", *analysis.SUMMARY_STATISTICS]
    assert sum(table._colWidths) <= analysis.AVAILABLE_WIDTH + 1e-6


def test_format_number():
    assert analysis.format_number(14.213559322033898) == "14.21"
    assert analysis.format_number(float("nan")) == "–"


def test_unnamed_column_warning():
    assert analysis.unnamed_column_warning(["a", "b"]) is None
    warning = analysis.unnamed_column_warning(["Unnamed: 0", "a"])
    assert "'Unnamed: 0'" in warning and "--exclude-col" in warning

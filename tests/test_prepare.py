import numpy as np
import pandas as pd
import pytest

from io_processing import MIN_SAMPLES, prepare_data, upload_files


def test_prepare_shapes_and_types(prepared_frames):
    real, syn = prepared_frames
    assert real.shape == syn.shape == (200, 6)
    assert list(real.columns) == list(syn.columns)
    assert not real.isna().any().any() and not syn.isna().any().any()
    assert all(dt == np.float64 for dt in real.dtypes)
    assert all(dt == np.float64 for dt in syn.dtypes)


def test_prepare_encodes_categoricals_and_is_deterministic():
    real = pd.DataFrame(
        {"a": range(50), "cat": ["x", "y"] * 25, "b": np.linspace(0, 1, 50)}
    )
    syn = real.assign(cat=["y", "z"] * 25)  # "z" unseen in real -> -1
    r1, s1 = prepare_data(real, syn, 40, 10)
    r2, s2 = prepare_data(real, syn, 40, 10)
    assert list(r1.columns) == ["a", "b", "cat"]  # numeric first, stable order
    assert set(r1["cat"].unique()) <= {0.0, 1.0}
    assert set(s1["cat"].unique()) <= {-1.0, 0.0, 1.0}
    assert (s1["cat"] == -1.0).any()
    pd.testing.assert_frame_equal(r1, r2)
    pd.testing.assert_frame_equal(s1, s2)


def test_prepare_selects_numeric_features_first():
    real = pd.DataFrame({"cat": ["x", "y"] * 10, "a": range(20), "b": range(20)})
    r, s = prepare_data(real, real, 20, 2)
    assert list(r.columns) == list(s.columns) == ["a", "b"]


def test_prepare_encodes_text_column_typed_differently_in_synthetic():
    real = pd.DataFrame({"a": range(20), "code": ["1", "2", "x", "y"] * 5})
    syn = real.assign(code=[1, 2, 3, 4] * 5)  # read as integers in the synthetic file
    r, s = prepare_data(real, syn, 20, 2)
    assert set(r["code"].unique()) == {0.0, 1.0, 2.0, 3.0}
    assert set(s["code"].unique()) == {0.0, 1.0, -1.0}


def test_prepare_rejects_missing_columns():
    real = pd.DataFrame({"a": range(20), "b": range(20)})
    with pytest.raises(ValueError, match="missing 1 column"):
        prepare_data(real, real[["a"]], 20, 2)


def test_prepare_drops_nans_in_synthetic():
    real = pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0)})
    syn = real.copy()
    syn.loc[:4, "a"] = np.nan
    _, s = prepare_data(real, syn, 100, 2)
    assert len(s) == 25 and not s.isna().any().any()


def test_prepare_drops_non_numeric_values_in_numeric_synthetic_columns():
    real = pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0)})
    syn = real.astype(object)
    syn.loc[:2, "b"] = "n/a"
    _, s = prepare_data(real, syn, 100, 2)
    assert len(s) == 27


def test_prepare_samples_with_independent_seeds():
    real = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0)})
    r, s = prepare_data(real, real.copy(), 50, 2)
    # Same input, different seeds: different rows are drawn
    assert not r["a"].equals(s["a"])


def test_prepare_requires_minimum_rows():
    real = pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0)})
    syn = real.copy()
    syn.loc[: 30 - MIN_SAMPLES, "a"] = np.nan  # leaves MIN_SAMPLES - 1 rows
    with pytest.raises(ValueError, match=f"at least {MIN_SAMPLES}"):
        prepare_data(real, syn, 100, 2)


def test_upload_files_rejects_missing_columns(tmp_path):
    real_path, syn_path = tmp_path / "r.csv", tmp_path / "s.csv"
    pd.DataFrame({"a": range(20), "b": range(20)}).to_csv(real_path, index=False)
    pd.DataFrame({"a": range(20)}).to_csv(syn_path, index=False)
    with pytest.raises(ValueError, match="missing 1 column"):
        upload_files(str(real_path), str(syn_path))


def test_upload_files_limits(csv_files):
    real_path, syn_path = csv_files
    data = upload_files(str(real_path), str(syn_path))
    assert data["max_samples"] == 300
    assert data["max_features"] == 6
    assert data["default_samples"] == 300
    assert data["default_features"] == 6


def test_prepare_excludes_columns():
    real = pd.DataFrame({"idx": range(20), "a": range(20), "b": np.arange(20.0) ** 2})
    r, s = prepare_data(real, real, 20, 10, exclude_columns=["idx"])
    assert list(r.columns) == list(s.columns) == ["a", "b"]


def test_prepare_rejects_unknown_excluded_column():
    real = pd.DataFrame({"a": range(20), "b": range(20)})
    with pytest.raises(ValueError, match="exclude not found.*nope"):
        prepare_data(real, real, 20, 2, exclude_columns=["nope"])


def test_upload_files_counts_features_without_excluded_columns(csv_files):
    real_path, syn_path = csv_files
    data = upload_files(str(real_path), str(syn_path), exclude_columns=["age"])
    assert data["max_features"] == 5
    assert "age" in data["columns"]  # all original columns, for choosing exclusions
    with pytest.raises(ValueError, match="not found"):
        upload_files(str(real_path), str(syn_path), exclude_columns=["nope"])

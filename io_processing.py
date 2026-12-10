from functools import cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

ALLOWED_EXTENSIONS = {"csv"}

# Fewest usable rows (after NaN removal) needed to run the analyses
MIN_SAMPLES = 10


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@cache
def read_csv_file(file, file_type):
    """Reads a CSV file and handles potential errors."""
    try:
        df = pd.read_csv(file)
        if df.empty:
            return (
                None,
                f"{file_type} file is empty. Please check the file and try again.",
            )
        return df, None  # No error
    except pd.errors.EmptyDataError:
        return (
            None,
            f"No columns to parse from the {file_type} file. Please check if it's a valid CSV.",
        )
    except Exception as e:  # noqa: BLE001 - report any read error as a clear message
        return None, f"Error reading {file_type} file: {e!s}"


def check_columns(df_orig, df_syn):
    """Raise if the synthetic data lacks any column of the original data."""
    missing = [c for c in df_orig.columns if c not in df_syn.columns]
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise ValueError(
            f"Synthetic data is missing {len(missing)} column(s) of the original data: {shown}"
        )


def check_excluded_columns(df_orig, exclude_columns):
    """Raise if a column to exclude is not a column of the original data."""
    unknown = [c for c in exclude_columns or [] if c not in df_orig.columns]
    if unknown:
        raise ValueError(
            f"Columns to exclude not found in the original data: {', '.join(unknown)}"
        )


def unnamed_columns(columns):
    """Columns whose CSV header was empty (pandas names them 'Unnamed: <n>')."""
    return [c for c in columns if str(c).startswith("Unnamed:")]


def upload_files(original_file, synthetic_file, exclude_columns=None):
    if original_file == "" or synthetic_file == "":
        raise ValueError("error: No selected files")

    if not (allowed_file(original_file) and allowed_file(synthetic_file)):
        raise ValueError("error: Only CSV files are allowed")

    # Read both files using the helper function
    df_orig_full, orig_error = read_csv_file(original_file, "original")
    if orig_error:
        raise ValueError(orig_error)

    df_syn_full, syn_error = read_csv_file(synthetic_file, "synthetic")
    if syn_error:
        raise ValueError(syn_error)

    check_columns(df_orig_full, df_syn_full)
    check_excluded_columns(df_orig_full, exclude_columns)

    # Only the original data's columns are analysed (the synthetic data has all of them),
    # without the columns the user excluded
    max_samples = min(len(df_orig_full), len(df_syn_full))
    max_features = df_orig_full.shape[1] - len(set(exclude_columns or []))
    default_samples = min(10000, max_samples)
    default_features = min(20, max_features)

    print(f"Original dataset size: {df_orig_full.shape}")
    print(f"Synthetic dataset size: {df_syn_full.shape}")

    return {
        "success": True,
        "notification_message": "Successfully uploaded files",
        "data_shapes_message": f"Original data shape: {df_orig_full.shape}<br>Synthetic data shape: {df_syn_full.shape}",
        "max_samples": max_samples,
        "max_features": max_features,
        "default_samples": default_samples,
        "default_features": default_features,
        "columns": df_orig_full.columns.tolist(),
    }


def drop_nans_max_data(df):
    if not df.isnull().values.any():
        print("No NaN values found in the DataFrame.")
        return df

    # Calculate the percentage of non-NaN values for rows and columns
    non_nan_rows = df.dropna(axis=0)
    non_nan_cols = df.dropna(axis=1)

    row_retained_data = non_nan_rows.size / df.size
    col_retained_data = non_nan_cols.size / df.size

    # Print the original size of the DataFrame
    print(f"Original DataFrame size: {df.shape}")

    # Print size after dropping rows and columns
    print(f"DataFrame size after dropping rows with NaNs: {non_nan_rows.shape}")
    print(f"DataFrame size after dropping columns with NaNs: {non_nan_cols.shape}")

    # Print the percentage of data retained
    print(f"Percentage of data retained by dropping rows: {row_retained_data:.2%}")
    print(f"Percentage of data retained by dropping columns: {col_retained_data:.2%}")

    # Decide and print which option retains more data
    if row_retained_data >= col_retained_data:
        print("Dropping rows retains more or equal data.")
        return non_nan_rows
    else:
        print("Dropping columns retains more data.")
        return non_nan_cols


def prepare_data(df_orig, df_syn, n_samples, n_features, exclude_columns=None):
    """
    Align, clean, encode, select features and sample the original/synthetic pair.
    Columns in exclude_columns are left out of the analysis.

    Returns two all-float DataFrames with the same columns and the same number of rows.
    """
    check_columns(df_orig, df_syn)
    check_excluded_columns(df_orig, exclude_columns)
    if exclude_columns:
        df_orig = df_orig.drop(columns=list(exclude_columns))

    # Original: drop NaN rows or columns (whichever keeps more data)
    df_orig = drop_nans_max_data(df_orig)
    df_syn = df_syn[df_orig.columns]

    # Select features (numeric columns first, then categorical), in file order
    numeric_features = df_orig.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in df_orig.columns if c not in numeric_features]
    selected_features = (numeric_features + categorical_features)[: max(1, n_features)]
    df_orig = df_orig[selected_features].copy()
    df_syn = df_syn[selected_features].copy()

    # Synthetic: values that are not numbers in numeric columns become NaN, then drop NaN rows
    for col in numeric_features:
        if col in selected_features:
            df_syn[col] = pd.to_numeric(df_syn[col], errors="coerce")
    n_syn_before = len(df_syn)
    df_syn = df_syn.dropna(axis=0)
    if len(df_syn) < n_syn_before:
        print(
            f"Dropped {n_syn_before - len(df_syn)} synthetic rows with missing values."
        )

    # Encode the text (non-numeric) columns, fitted on the original data only
    cat_features = [c for c in categorical_features if c in selected_features]
    if cat_features:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df_orig[cat_features] = encoder.fit_transform(df_orig[cat_features].astype(str))
        df_syn[cat_features] = encoder.transform(df_syn[cat_features].astype(str))

    # Sample both datasets to the same size, with independent seeds
    n_samples = min(n_samples, len(df_orig), len(df_syn))
    if n_samples < MIN_SAMPLES:
        raise ValueError(
            f"Only {n_samples} usable rows after cleaning; at least {MIN_SAMPLES} are needed"
        )
    df_orig = df_orig.sample(n=n_samples, random_state=42).reset_index(drop=True)
    df_syn = df_syn.sample(n=n_samples, random_state=43).reset_index(drop=True)

    return df_orig.astype(float), df_syn.astype(float)


def process_uploaded_files(
    original_file, synthetic_file, n_samples, n_features, exclude_columns=None
):
    df_orig, orig_error = read_csv_file(original_file, "original")
    if orig_error:
        raise ValueError(orig_error)
    df_syn, syn_error = read_csv_file(synthetic_file, "synthetic")
    if syn_error:
        raise ValueError(syn_error)

    return prepare_data(df_orig, df_syn, n_samples, n_features, exclude_columns)

from functools import cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

ALLOWED_EXTENSIONS = {"csv"}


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
    except Exception as e:
        return None, f"Error reading {file_type} file: {str(e)}"


def upload_files(original_file, synthetic_file):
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

    max_samples = min(len(df_orig_full), len(df_syn_full))
    max_features = min(df_orig_full.shape[1], df_syn_full.shape[1])
    default_samples = min(10000, len(df_orig_full), len(df_syn_full))
    default_features = min(20, len(df_orig_full.columns), len(df_syn_full.columns))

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


def process_uploaded_files(original_file, synthetic_file, n_samples, n_features):
    df_orig, _ = read_csv_file(original_file, "original")
    df_syn, _ = read_csv_file(synthetic_file, "synthetic")

    df_orig = drop_nans_max_data(df_orig)

    # align columns to be sure
    df_syn = df_syn[df_orig.columns]

    # Select features (prioritize numeric columns)
    numeric_features = df_orig.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df_orig.select_dtypes(exclude=[np.number]).columns.tolist()
    selected_features = (
        numeric_features[:n_features]
        + categorical_features[: max(0, n_features - len(numeric_features))]
    )

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    # Fit the encoder on the original dataframe
    encoder.fit(df_orig.select_dtypes(include=["object"]))

    # Transform the original dataframe
    df_orig_encoded = df_orig.copy()
    df_orig_encoded[df_orig.select_dtypes(include=["object"]).columns] = (
        encoder.transform(df_orig.select_dtypes(include=["object"]))
    )

    # Transform the synthetic dataframe
    df_syn_encoded = df_syn.copy()
    df_syn_encoded[df_syn.select_dtypes(include=["object"]).columns] = (
        encoder.transform(df_syn.select_dtypes(include=["object"]))
    )

    # Convert encoded data back to dataframes
    df_orig = df_orig_encoded.copy()
    df_syn = df_syn_encoded.copy()

    if df_orig is None or df_syn is None:
        return None, None

    # Ensure both datasets have the same columns
    common_columns = list(set(df_orig.columns) & set(df_syn.columns))
    df_orig = df_orig[common_columns]
    df_syn = df_syn[common_columns]

    # Handle case where n_samples is larger than available data
    n_samples = min(n_samples, len(df_orig), len(df_syn))
    df_orig = df_orig.sample(n=n_samples, random_state=42)
    df_syn = df_syn.sample(n=n_samples, random_state=42)

    # Handle case where n_features is larger than available features
    n_features = min(n_features, len(common_columns))

    df_orig = df_orig[selected_features]
    df_syn = df_syn[selected_features]

    return df_orig, df_syn

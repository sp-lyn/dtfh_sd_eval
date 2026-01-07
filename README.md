> Credits: The core analysis functionality in this repo is adopted from https://github.com/unnir/dtfh_synth_data_eval. Some new analysis features are added and all the functionality is wrapped into a CLI.


# Synthetic vs Real Data Evaluation CLI

This package provides a command-line interface (CLI) for evaluating synthetic datasets against real datasets and generating a comprehensive PDF report.

It supports:

- Statistical comparison between real and synthetic datasets
- k-anonymity–based privacy analysis (optional)
- Attribute Disclosure Analysis (optional)
- Automatic figure and table generation into a single PDF report
- Both batch (non-interactive) and interactive execution modes

The tool operates on CSV files and is suitable for automated pipelines and analyst-driven workflows.

---

## Installation

**Requirements**: Python 3.10 or higher

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.in
```

Or using `uv`:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.in
```

You will also need CSV input files for:

- original dataset
- synthetic dataset

---

## Running the CLI

The CLI exposes two top-level commands:

- `run` – non-interactive batch mode
- `interactive` – interactive prompt-driven mode

Both commands require two positional arguments:

1. `original_file` – path to original dataset (CSV)
2. `synthetic_file` – path to synthetic dataset (CSV)

Both commands produce a PDF report.

---

## Option 1 – Batch (non-interactive) mode

This mode is suitable for automation, scripting, and reproducible runs, including headless environments.

### Command

`python cli.py run [OPTIONS] ORIGINAL_FILE SYNTHETIC_FILE`

### Required positional arguments

- `original_file`: Path to original dataset (CSV)
- `synthetic_file`: Path to synthetic dataset (CSV)

### Main options

- `--n-samples`: Number of rows sampled from each dataset. Default is automatically chosen as min(10,000, rows_in_original, rows_in_synthetic) and capped by the smaller dataset.
- `--n-features`: Number of columns to include. Default is min(20, shared_column_count) with numeric columns prioritized first.
- `--sensitive-col`: Sensitive columns for k-anonymity analysis. Repeat to specify multiple columns. If omitted, k-anonymity is skipped.
- `--qid-col`: Quasi-identifier columns for Attribute Disclosure Analysis. Must be used together with `--ad-sensitive-col`.
- `--ad-sensitive-col`: Sensitive attribute column for Attribute Disclosure Analysis. Must be used together with `--qid-col`.
- `--output`, `-o`: Output PDF filename. Default: report.pdf

### Important behaviour and validation rules

- `n_samples` must be between 2 and the computed maximum
- `n_features` must be between 2 and the computed maximum
- if `--sensitive-col` is not provided, k-anonymity analysis is omitted
- Attribute Disclosure Analysis requires both:
  - `--qid-col`
  - `--ad-sensitive-col`
- providing only one of the above results in an error

### Example

See `batch.sh` for an example, or see the example command below:

```bash
python cli.py run \
  ./sample_data/simplified_original_dtfh_data.csv \
  ./sample_data/synthetic_dtfh_data.csv \
  --n-samples 295 \
  --n-features 20 \
  --sensitive-col encounters_encounterClass \
  --sensitive-col patient_demographics_age \
  --qid-col vital_signs_heartRate_value_p1d \
  --qid-col lab_results_hdl_value_p1d \
  --ad-sensitive-col lab_results_albuminUS_value_p1d \
  --output report.pdf
```

---

## Option 2 – Interactive mode

This mode is suitable for exploratory work or when users prefer guided terminal prompts.

**Note**: Press Ctrl+C at any prompt to abort and exit the program.

Instead of specifying analysis parameters on the command line, the program prompts you for:

- number of samples
- number of features
- sensitive columns for k-anonymity (optional)
- QID and sensitive attribute columns for Attribute Disclosure Analysis (optional)

### Command

```bash
python cli.py interactive [OPTIONS] ORIGINAL_FILE SYNTHETIC_FILE
```

### Required positional arguments

- `original_file`: Path to original dataset (CSV)
- `synthetic_file`: Path to synthetic dataset (CSV)

### Options

- `--output`, `-o`: Output PDF filename. Default: report.pdf

### Example

See `interactive.sh` or run:

```bash
python cli.py interactive \
  ./sample_data/simplified_original_dtfh_data.csv \
  ./sample_data/synthetic_dtfh_data.csv \
  --output report_interactive.pdf
```

During execution, the program will:

1. Infer defaults and maximum values for samples and features
2. Prompt for user-confirmed values
3. Allow optional selection of privacy analysis inputs
4. Generate the requested PDF report

---

## Getting Help

To see all available commands:

```bash
python cli.py --help
```

To see help for a specific command:

```bash
python cli.py run --help
python cli.py interactive --help
```

---

## Output

Both modes produce a consolidated PDF report that includes:

- dataset sampling summary
- feature selection summary
- statistical comparison between real and synthetic data
- privacy risk metrics when enabled:
  - k-anonymity analysis
  - Attribute Disclosure Analysis
- tables and figures

---

## Notes

- Attribute Disclosure Analysis runs only if both QID columns and a sensitive attribute column are provided
- k-anonymity requires sensitive columns
- All provided column names must exist in the dataset, otherwise validation errors are raised
- `n_samples` and `n_features` are automatically computed if not specified, but must be ≥ 2 when provided
- Validation errors will halt execution with informative error messages

---

## Troubleshooting

**Invalid column names**: Ensure all column names specified with `--sensitive-col`, `--qid-col`, or `--ad-sensitive-col` exist in both datasets.

**Sample/feature count errors**: Verify that your `--n-samples` and `--n-features` values are within the allowed range (shown when running interactive mode or when an error occurs).

**Attribute Disclosure Analysis errors**: Both `--qid-col` and `--ad-sensitive-col` must be provided together, or both omitted.

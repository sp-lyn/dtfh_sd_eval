# Synthetic vs Real Data Evaluation CLI

This package provides a command-line interface (CLI) for evaluating synthetic datasets against real datasets and generating a comprehensive PDF report.

It supports:

- Statistical comparison between real and synthetic datasets
- k-anonymity–based privacy analysis (optional)
- Attribute Disclosure Analysis (optional)
- A graded summary (Good / Moderate / Poor) of utility and privacy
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

The synthetic dataset must contain every column of the original dataset (extra columns are ignored).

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
- `--n-features`: Number of columns to include. Default is min(20, shared_column_count) with numeric columns prioritized first. Excluded columns are not counted.
- `--exclude-col`: Column to leave out of the analysis, such as a row index or an ID. Repeat to exclude multiple columns. By default all columns are analysed.
- `--sensitive-col`: Sensitive columns for k-anonymity analysis (computed on the synthetic data). Repeat to specify multiple columns. If omitted, k-anonymity is skipped.
- `--qid-col`: Quasi-identifier columns for Attribute Disclosure Analysis. Must be used together with `--ad-sensitive-col`.
- `--ad-sensitive-col`: Sensitive attribute column for Attribute Disclosure Analysis. Must be used together with `--qid-col`, and must not also be a QID column.
- `--output`, `-o`: Output PDF filename. Default: report.pdf

### Important behaviour and validation rules

- `n_samples` must be between 10 and the computed maximum
- `n_features` must be between 2 and the computed maximum
- at least 10 rows must remain after rows with missing values are removed
- if `--sensitive-col` is not provided, k-anonymity analysis is omitted
- Attribute Disclosure Analysis requires both:
  - `--qid-col`
  - `--ad-sensitive-col`
- providing only one of the above results in an error
- a column given with `--exclude-col` cannot also be used with `--sensitive-col`, `--qid-col` or `--ad-sensitive-col`
- the sensitive attribute column cannot also be one of the QID columns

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

- columns to exclude from the analysis (optional)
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

Both modes print a graded summary to the terminal and produce a consolidated PDF report that includes:

- a summary scorecard: overall utility and privacy grades, and a grade for each headline metric
- dataset sampling summary
- feature selection summary
- statistical comparison between real and synthetic data
- privacy risk metrics when enabled:
  - k-anonymity analysis
  - Attribute Disclosure Analysis
- tables and figures

### Data preparation

Before the analysis, both datasets are prepared in the same way:

- missing values: in the original data, rows or columns with missing values are dropped (whichever keeps more data); in the synthetic data, rows with missing values are dropped, as are rows with a non-numeric value in a column that is numeric in the original data
- excluded columns (`--exclude-col`) are removed from both datasets
- feature selection: numeric columns first, then text columns, in file order
- text columns are encoded as integers, fitted on the original data; synthetic values not seen in the original data are encoded as -1
- the original and synthetic data are sampled independently (seeds 42 and 43) to the same number of rows

### Attribute Disclosure Analysis

A random forest is trained on the synthetic data to predict the sensitive attribute from the QID columns, imitating an attacker who holds the synthetic data and knows some attributes of a real person. It is scored with the macro one-vs-rest AUC on the original records (members) and on the same records with the sensitive attribute shuffled (a non-member baseline with no signal). Sensitive attributes with more than 20 unique values are first binned into 5 quantiles (fewer if quantiles coincide).

Relative vulnerability = AUC(member) − AUC(non-member). Values near 0 mean the synthetic data does not help to infer the attribute for real people.

### Grades

| Metric | Good | Moderate | Poor |
|---|---|---|---|
| Feature distributions: share of features with KS statistic D < 0.1 | ≥ 80% | ≥ 50% | < 50% |
| Correlations: share of feature pairs whose correlation differs by more than 0.2 | ≤ 5% | ≤ 20% | > 20% |
| Distinguishability: mean accuracy of three real-vs-synthetic classifiers | ≤ 0.6 | ≤ 0.8 | > 0.8 |
| Distance to closest record (mean, in raw feature units) | ≥ 1.0 | ≥ 0.5 | < 0.5 |
| Exact duplicates (% of synthetic rows) | ≤ 1% | ≤ 5% | > 5% |
| Membership disclosure (F-relative) | ≤ 0.05 | ≤ 0.15 | > 0.15 |
| k-anonymity (k, on the synthetic data) | ≥ 5 | ≥ 2 | 1 |
| Attribute disclosure (relative vulnerability) | ≤ 0.02 | ≤ 0.1 | > 0.1 |

The overall utility grade averages the first three metrics and the overall privacy grade averages DCR, duplicates and membership disclosure (Good = 2, Moderate = 1, Poor = 0; an average ≥ 1.5 is Good, ≥ 0.75 Moderate). k-anonymity and attribute disclosure depend on the selected columns and are graded separately.

---

## Running the tests

With the virtual environment active (the dependencies include `pytest`):

```bash
python -m pytest
```

The tests in `tests/test_report.py` render the full PDF report and take about a minute.

---

## Notes

- Attribute Disclosure Analysis runs only if both QID columns and a sensitive attribute column are provided
- k-anonymity requires sensitive columns
- All provided column names must exist in the dataset, otherwise validation errors are raised
- Every column of the original dataset is analysed unless you exclude it; the tool does not remove columns on its own. A column with an empty header in the CSV (shown by pandas as `Unnamed: 0`, `Unnamed: 1`, ...) is analysed like any other, but the tool prints a warning and notes it in the report, because it is often a row index saved with the data (pandas `DataFrame.to_csv()` does this by default). A row index differs between the original and synthetic data and distorts the distinguishability, DCR and KS results; leave it out with `--exclude-col "Unnamed: 0"` if that is what it is.
- `n_samples` and `n_features` are automatically computed if not specified; when provided, `n_samples` must be ≥ 10 and `n_features` ≥ 2
- Validation errors will halt execution with informative error messages

---

## Troubleshooting

**Invalid column names**: Ensure all column names specified with `--sensitive-col`, `--qid-col`, `--ad-sensitive-col` or `--exclude-col` exist in both datasets. Column names that contain spaces, such as `Unnamed: 0`, must be quoted on the command line.

**Missing columns**: The synthetic dataset must contain every column of the original dataset; the error message lists the missing ones.

**Too few usable rows**: At least 10 rows must remain after rows with missing values are removed.

**Sample/feature count errors**: Verify that your `--n-samples` and `--n-features` values are within the allowed range (shown when running interactive mode or when an error occurs).

**Attribute Disclosure Analysis errors**: Both `--qid-col` and `--ad-sensitive-col` must be provided together, or both omitted. The sensitive attribute must not be a QID column. If the analysis cannot be computed for the selected columns (for example, the sensitive attribute is constant in the original or synthetic data, or it has at most 20 distinct values in the original data but continuous values in the synthetic data), it is skipped with a warning and the reason is stated in the report; the rest of the report is still produced.

---

## Credits

This project started from [unnir/dtfh_synth_data_eval](https://github.com/unnir/dtfh_synth_data_eval), whose choice of analyses and report structure it keeps. Since then the analysis code has been substantially revised: several metric calculations were corrected (exact duplicates, the correlation difference, k-anonymity, data preparation, the discriminative models), attribute disclosure analysis and graded summaries were added, and everything is wrapped in a command-line interface.

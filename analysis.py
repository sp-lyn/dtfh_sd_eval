import io
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.multiclass import type_of_target

from visualization import (
    create_image,
    create_plotly_image,
    plotly_attribute_disclosure,
    plotly_correlation_heatmap,
    plotly_dcr_histogram,
    plotly_decision_tree,
    plotly_discriminative_results,
    plotly_histogram,
    plotly_pca,
    plotly_scatter,
)

SEED = 42

# Attribute disclosure: sensitive attributes with more unique values than this are
# binned into CONTINUOUS_BINS quantiles before being treated as a classification target
MAX_TARGET_CLASSES = 20
CONTINUOUS_BINS = 5

# Grading thresholds: metric -> (good, moderate, higher_is_better)
GRADE_THRESHOLDS = {
    # share of features with KS D < 0.1
    "ks_small_share": (0.8, 0.5, True),
    # share of feature pairs whose correlation differs by more than 0.2
    "correlation_large_share": (0.05, 0.2, False),
    # mean classifier accuracy (0.5 = indistinguishable)
    "discriminative_accuracy": (0.6, 0.8, False),
    # mean distance to closest record, in raw feature units
    "dcr_mean": (1.0, 0.5, True),
    # percentage of synthetic rows that are copies of an original row
    "duplicates_percentage": (1.0, 5.0, False),
    # F-relative
    "membership_f_rel": (0.05, 0.15, False),
    # k (on the synthetic data)
    "k_anonymity": (5, 2, True),
    # relative vulnerability = AUC(member) - AUC(non-member)
    "attribute_disclosure": (0.02, 0.1, False),
}
GRADE_LABELS = {"good": "Good", "moderate": "Moderate", "poor": "Poor"}
GRADE_COLORS = {
    "good": colors.HexColor("#2f9e44"),
    "moderate": colors.HexColor("#f08c00"),
    "poor": colors.HexColor("#e03131"),
}
GRADE_POINTS = {"good": 2, "moderate": 1, "poor": 0}

KS_ALPHA = 0.05
CORRELATION_LARGE_DIFF = 0.2


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------


def unnamed_column_warning(columns):
    """Warning about analysed columns without a CSV header (likely a saved row index)."""
    unnamed = [c for c in columns if str(c).startswith("Unnamed:")]
    if not unnamed:
        return None
    names = ", ".join(f"'{c}'" for c in unnamed)
    return (
        f"Column(s) {names} have no header in the CSV file. If they are a row index "
        "saved with the data, they affect the distinguishability, DCR and KS results; "
        "use --exclude-col to leave them out."
    )


def grade(value, good, moderate, higher_is_better=False):
    """Return "good", "moderate" or "poor" for a value given two thresholds."""
    if higher_is_better:
        return "good" if value >= good else "moderate" if value >= moderate else "poor"
    return "good" if value <= good else "moderate" if value <= moderate else "poor"


def grade_metric(metric, value):
    good, moderate, higher_is_better = GRADE_THRESHOLDS[metric]
    return grade(value, good, moderate, higher_is_better)


def overall_grade(levels):
    """Overall level from several levels (average of good=2 / moderate=1 / poor=0)."""
    known = [level for level in levels if level is not None]
    if not known:
        return None
    avg = sum(GRADE_POINTS[level] for level in known) / len(known)
    return "good" if avg >= 1.5 else "moderate" if avg >= 0.75 else "poor"


def ks_effect(statistic):
    """Size of the difference indicated by a KS statistic D."""
    if statistic < 0.1:
        return "Small"
    if statistic < 0.3:
        return "Moderate"
    return "Large"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_ks_statistic(df_orig, df_syn, column):
    statistic, p_value = ks_2samp(df_orig[column], df_syn[column])
    return statistic, p_value


def ks_tests(df_orig, df_syn, alpha=KS_ALPHA):
    rows = []
    for column in df_orig.columns:
        statistic, p_value = compute_ks_statistic(df_orig, df_syn, column)
        rows.append(
            {
                "feature": column,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "different": bool(p_value < alpha),
                "effect": ks_effect(statistic),
            }
        )
    return rows


def correlation_difference_summary(corr_diff):
    """Summarise corr(original) - corr(synthetic) over the upper triangle, ignoring NaNs."""
    values = np.abs(corr_diff.to_numpy())[np.triu_indices(len(corr_diff), k=1)]
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return None
    n_large = int((values > CORRELATION_LARGE_DIFF).sum())
    return {
        "n_pairs": len(values),
        "n_large": n_large,
        "large_share": n_large / len(values),
        "mean_abs": float(values.mean()),
        "max_abs": float(values.max()),
    }


def compute_pca(df_orig, df_syn):
    scaled_data = StandardScaler().fit_transform(pd.concat([df_orig, df_syn], axis=0))
    pca = PCA(n_components=min(2, scaled_data.shape[1]))
    projected = pca.fit_transform(scaled_data)
    if projected.shape[1] == 1:
        projected = np.column_stack([projected, np.zeros(len(projected))])
    return {
        "original": projected[: len(df_orig)],
        "synthetic": projected[len(df_orig) :],
        "explained_variance": [float(v) for v in pca.explained_variance_ratio_],
    }


def _labelled(df_orig, df_syn):
    """Stack original (label 1) and synthetic (label 0) data."""
    X = pd.concat([df_orig, df_syn], ignore_index=True)
    y = np.concatenate([np.ones(len(df_orig)), np.zeros(len(df_syn))])
    return X, y


def discriminative_measure(df_orig, df_syn):
    """How well classifiers tell original from synthetic records (accuracy ~0.5 is ideal)."""
    X, y = _labelled(df_orig, df_syn)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "report": classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["Synthetic", "Original"],
                output_dict=True,
                zero_division=0,
            ),
        }

    overall_accuracy = float(np.mean([r["accuracy"] for r in results.values()]))
    return {"models": results, "overall_accuracy": overall_accuracy}


def dcr_analysis(df_orig, df_syn):
    """Distance from each synthetic record to its closest original record."""
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(df_orig)
    distances, _ = nn.kneighbors(df_syn)
    return distances.flatten()


def compute_duplicates(df_orig, df_syn):
    """Number of synthetic rows that are exact (whole-row) copies of some original row."""
    orig_rows = set(map(tuple, df_orig.to_numpy()))
    return int(sum(tuple(row) in orig_rows for row in df_syn.to_numpy()))


def compute_k_anonymity(df, sensitive_columns):
    missing = [c for c in sensitive_columns or [] if c not in df.columns]
    if not sensitive_columns or missing:
        raise ValueError("Select at least one valid column for k-anonymity")
    return int(df.groupby(list(sensitive_columns)).size().min())


# Additional privacy measures
def membership_disclosure_frel(df_orig, df_syn):
    # Label original as 1 (member), synthetic as 0 (non-member)
    X, y = _labelled(df_orig, df_syn)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    f1 = float(f1_score(y_test, y_pred))

    # Naive baseline: F1 from always guessing "member"
    p = float(y_test.mean())
    f1_naive = 2 * p / (1 + p) if p != 0 else 0.0

    f_rel = f1 - f1_naive
    return {"f1_score": f1, "f1_naive": f1_naive, "f_rel": f_rel}


def _target_classes(orig_col, syn_col):
    """Discretise a sensitive attribute so it can be used as a classification target."""
    if orig_col.nunique() <= MAX_TARGET_CLASSES:
        return orig_col, syn_col, False
    edges = np.unique(np.quantile(orig_col, np.linspace(0, 1, CONTINUOUS_BINS + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return (
        pd.Series(pd.cut(orig_col, edges, labels=False), index=orig_col.index),
        pd.Series(pd.cut(syn_col, edges, labels=False), index=syn_col.index),
        True,
    )


def _macro_ovr_auc(y_true, proba, classes):
    """Macro one-vs-rest AUC over the classes that have both positives and negatives."""
    aucs = []
    for i, cls in enumerate(classes):
        positives = y_true == cls
        if 0 < positives.sum() < len(y_true):
            aucs.append(roc_auc_score(positives, proba[:, i]))
    if not aucs:
        raise ValueError("Sensitive attribute has too little variation to evaluate")
    return float(np.mean(aucs))


def attribute_disclosure_vulnerability(df_orig, df_syn, qid_cols, ad_sensitive_column):
    """
    Can an attacker holding the synthetic data infer a real person's sensitive attribute
    from their quasi-identifiers?

    A random forest trained on the synthetic data (QIDs -> sensitive attribute) is scored
    on the original records (members) and on the same records with the sensitive attribute
    permuted (a no-signal, non-member baseline), using macro one-vs-rest AUC.
    Relative vulnerability = AUC(member) - AUC(non-member).
    """
    if not qid_cols:
        raise ValueError("Select at least one quasi-identifier column")
    if not ad_sensitive_column:
        raise ValueError("Select a sensitive attribute")
    if ad_sensitive_column in qid_cols:
        raise ValueError("The sensitive attribute cannot also be a quasi-identifier")
    unknown = [c for c in [*qid_cols, ad_sensitive_column] if c not in df_orig.columns]
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(unknown)}")

    y_orig, y_syn, binned = _target_classes(
        df_orig[ad_sensitive_column], df_syn[ad_sensitive_column]
    )
    if y_orig.nunique() < 2:
        raise ValueError(
            f"The sensitive attribute '{ad_sensitive_column}' is constant in the original "
            "data, so there is nothing to disclose"
        )
    if y_syn.nunique() < 2:
        raise ValueError(
            f"The sensitive attribute '{ad_sensitive_column}' is constant in the synthetic data"
        )
    if not binned and type_of_target(y_syn) == "continuous":
        raise ValueError(
            f"The sensitive attribute '{ad_sensitive_column}' has {y_orig.nunique()} distinct "
            f"values in the original data (at most {MAX_TARGET_CLASSES}), so it is treated as "
            "categorical, but its synthetic values are continuous"
        )

    # Train on synthetic data, predict for the original records
    model = RandomForestClassifier(n_estimators=100, random_state=SEED)
    model.fit(df_syn[qid_cols], y_syn)
    proba = model.predict_proba(df_orig[qid_cols])

    y_member = y_orig.to_numpy()
    y_nonmember = np.random.default_rng(SEED).permutation(y_member)
    auc_member = _macro_ovr_auc(y_member, proba, model.classes_)
    auc_nonmember = _macro_ovr_auc(y_nonmember, proba, model.classes_)

    return {
        "auc_member": auc_member,
        "auc_nonmember": auc_nonmember,
        "relative_vulnerability": auc_member - auc_nonmember,
        "n_classes": len(model.classes_),
        "binned": binned,
    }


# ---------------------------------------------------------------------------
# All analyses
# ---------------------------------------------------------------------------


def evaluate(
    df_orig, df_syn, sensitive_columns=None, qid_cols=None, ad_sensitive_column=None
):
    """Run every analysis on prepared data and return the results with their grades."""
    ks = ks_tests(df_orig, df_syn)
    n_small = sum(r["effect"] == "Small" for r in ks)
    small_share = n_small / len(ks) if ks else 0.0

    corr_orig, corr_syn = df_orig.corr(), df_syn.corr()
    corr_diff = corr_orig - corr_syn
    corr_summary = correlation_difference_summary(corr_diff)

    disc = discriminative_measure(df_orig, df_syn)
    dcr_values = dcr_analysis(df_orig, df_syn)
    n_duplicates = compute_duplicates(df_orig, df_syn)
    duplicate_percentage = 100 * n_duplicates / len(df_syn)
    membership = membership_disclosure_frel(df_orig, df_syn)

    results = {
        "ks": {
            "tests": ks,
            "n_small": n_small,
            "small_share": small_share,
            "grade": grade_metric("ks_small_share", small_share),
        },
        "correlation": {
            "original": corr_orig,
            "synthetic": corr_syn,
            "difference": corr_diff,
            "summary": corr_summary,
            "grade": (
                grade_metric("correlation_large_share", corr_summary["large_share"])
                if corr_summary
                else None
            ),
        },
        "discriminative": {
            **disc,
            "grade": grade_metric("discriminative_accuracy", disc["overall_accuracy"]),
        },
        "dcr": {
            "values": dcr_values,
            "mean": float(dcr_values.mean()),
            "grade": grade_metric("dcr_mean", float(dcr_values.mean())),
        },
        "duplicates": {
            "count": n_duplicates,
            "percentage": duplicate_percentage,
            "grade": grade_metric("duplicates_percentage", duplicate_percentage),
        },
        "membership": {
            **membership,
            "grade": grade_metric("membership_f_rel", membership["f_rel"]),
        },
        "k_anonymity": None,
        "attribute_disclosure": None,
        # Reason why a requested attribute disclosure analysis could not be computed
        "attribute_disclosure_skipped": None,
        "pca": compute_pca(df_orig, df_syn),
    }

    if sensitive_columns:
        k = compute_k_anonymity(df_syn, sensitive_columns)
        results["k_anonymity"] = {
            "columns": list(sensitive_columns),
            "k": k,
            "grade": grade_metric("k_anonymity", k),
        }

    if qid_cols and ad_sensitive_column:
        # The analysis is optional: if the selected columns do not allow it (e.g. a
        # sensitive attribute that is constant), skip it and report why
        try:
            ad = attribute_disclosure_vulnerability(
                df_orig, df_syn, qid_cols, ad_sensitive_column
            )
        except ValueError as e:
            results["attribute_disclosure_skipped"] = {
                "qid_cols": list(qid_cols),
                "sensitive": ad_sensitive_column,
                "reason": str(e),
            }
        else:
            results["attribute_disclosure"] = {
                **ad,
                "qid_cols": list(qid_cols),
                "sensitive": ad_sensitive_column,
                "grade": grade_metric(
                    "attribute_disclosure", ad["relative_vulnerability"]
                ),
            }

    results["overall"] = {
        "utility": overall_grade(
            [results[key]["grade"] for key in ("ks", "correlation", "discriminative")]
        ),
        "privacy": overall_grade(
            [results[key]["grade"] for key in ("dcr", "duplicates", "membership")]
        ),
    }
    return results


def scorecard(results):
    """Rows of (aspect, metric, value, grade) for the headline metrics."""
    rows = []
    ks = results["ks"]
    rows.append(
        (
            "Utility",
            "Feature distributions (features with KS D < 0.1)",
            f"{ks['n_small']}/{len(ks['tests'])}",
            ks["grade"],
        )
    )
    corr = results["correlation"]
    if corr["summary"]:
        s = corr["summary"]
        rows.append(
            (
                "Utility",
                f"Correlations (pairs whose r differs by > {CORRELATION_LARGE_DIFF})",
                f"{s['n_large']}/{s['n_pairs']}",
                corr["grade"],
            )
        )
    rows.append(
        (
            "Utility",
            "Distinguishability (mean classifier accuracy)",
            f"{results['discriminative']['overall_accuracy']:.3f}",
            results["discriminative"]["grade"],
        )
    )
    rows.append(
        (
            "Privacy",
            "Distance to closest record (mean)",
            f"{results['dcr']['mean']:.3f}",
            results["dcr"]["grade"],
        )
    )
    rows.append(
        (
            "Privacy",
            "Exact duplicates",
            f"{results['duplicates']['percentage']:.2f}%",
            results["duplicates"]["grade"],
        )
    )
    rows.append(
        (
            "Privacy",
            "Membership disclosure (F-relative)",
            f"{results['membership']['f_rel']:.3f}",
            results["membership"]["grade"],
        )
    )
    if results["k_anonymity"]:
        rows.append(
            (
                "Privacy",
                "k-anonymity (synthetic data)",
                str(results["k_anonymity"]["k"]),
                results["k_anonymity"]["grade"],
            )
        )
    if results["attribute_disclosure"]:
        rows.append(
            (
                "Privacy",
                "Attribute disclosure (relative vulnerability)",
                f"{results['attribute_disclosure']['relative_vulnerability']:.3f}",
                results["attribute_disclosure"]["grade"],
            )
        )
    return rows


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------


def create_table(data):
    if isinstance(data, pd.DataFrame):
        # If it's a DataFrame, convert it to a list of lists
        data = [data.columns.tolist()] + data.values.tolist()
    elif not isinstance(data, list):
        # If it's neither a DataFrame nor a list, raise an error
        raise ValueError("Input must be a DataFrame or a list of lists")

    t = Table(data)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.black),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 10),
                ("TOPPADDING", (0, 1), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 6),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ]
        )
    )
    return t


# Width available for content on a letter page with the default 1 inch margins
AVAILABLE_WIDTH = letter[0] - 2 * 72
SUMMARY_STATISTICS = ["mean", "std", "min", "25%", "50%", "75%", "max"]


def format_number(value):
    """Format a number with 4 significant digits (a dash for NaN)."""
    return "–" if pd.isna(value) else f"{value:.4g}"


def describe_table(df, styles):
    """Summary statistics with one row per feature, sized to fit the page width."""
    stats = df.describe().T[SUMMARY_STATISTICS]
    cell_style = styles["BodyText"].clone("describe_cell", fontSize=7, leading=8)
    header = ["Feature", *SUMMARY_STATISTICS]
    rows = [header] + [
        [Paragraph(escape(str(feature)), cell_style), *map(format_number, values)]
        for feature, values in stats.iterrows()
    ]

    feature_width = AVAILABLE_WIDTH * 0.3
    stat_width = (AVAILABLE_WIDTH - feature_width) / len(SUMMARY_STATISTICS)
    t = Table(
        rows,
        colWidths=[feature_width] + [stat_width] * len(SUMMARY_STATISTICS),
        repeatRows=1,  # repeat the header when the table continues on the next page
    )
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 7),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ]
        )
    )
    return t


def grade_paragraph(level, styles):
    if level is None:
        return Paragraph("<b>Grade:</b> n/a", styles["Normal"])
    color = GRADE_COLORS[level].hexval().replace("0x", "#")
    return Paragraph(
        f'<b>Grade: <font color="{color}">{GRADE_LABELS[level]}</font></b>',
        styles["Normal"],
    )


def generate_comprehensive_pdf_report(df_orig, df_syn, results, excluded_columns=None):
    """Build the PDF report from prepared data and the results of evaluate()."""
    features = df_orig.columns.tolist()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("Comprehensive Data Comparison Report", styles["Title"]))
    story.append(Spacer(1, 12))

    # Manual Table of Contents
    story.append(Paragraph("Table of Contents", styles["Heading1"]))
    toc_items = [
        "0. Summary",
        "1. Basic Statistics",
        "2. Discriminative Measure",
        "3. Statistical Tests",
        "4. Privacy Measures",
        "5. Correlation Analysis",
        "6. Dimensionality Reduction",
        "7. Feature Distributions",
        "8. Feature Relationships",
        "9. Decision Tree Visualization",
    ]
    for item in toc_items:
        story.append(Paragraph(item, styles["Normal"]))
    story.append(PageBreak())

    # 0. Summary
    story.append(Paragraph("0. Summary", styles["Heading1"]))
    warning = unnamed_column_warning(features)
    if warning:
        color = GRADE_COLORS["moderate"].hexval().replace("0x", "#")
        story.append(
            Paragraph(
                f'<font color="{color}"><b>Warning:</b></font> {escape(warning)}',
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 12))
    for aspect in ("utility", "privacy"):
        story.append(
            Paragraph(
                f"Overall {aspect} (from the headline metrics below):", styles["Normal"]
            )
        )
        story.append(grade_paragraph(results["overall"][aspect], styles))
        story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Overall utility combines feature distributions, correlations and "
            "distinguishability; overall privacy combines DCR, exact duplicates and "
            "membership disclosure. k-anonymity and attribute disclosure are graded "
            "separately because they depend on the selected columns.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))
    rows = scorecard(results)
    table = create_table(
        [["Aspect", "Metric", "Value", "Grade"]]
        + [[a, m, v, GRADE_LABELS[g]] for a, m, v, g in rows]
    )
    table.setStyle(
        TableStyle(
            [("FONTSIZE", (0, 1), (-1, -1), 8)]
            + [
                ("TEXTCOLOR", (3, i), (3, i), GRADE_COLORS[g])
                for i, (_, _, _, g) in enumerate(rows, start=1)
            ]
        )
    )
    story.append(table)
    story.append(PageBreak())

    # 1. Basic Statistics
    story.append(Paragraph("1. Basic Statistics", styles["Heading1"]))
    story.append(
        Paragraph(
            f"Original data shape: {df_orig.shape}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"Synthetic data shape: {df_syn.shape}",
            styles["Normal"],
        )
    )
    if excluded_columns:
        story.append(
            Paragraph(
                "Columns excluded from the analysis: "
                f"{escape(', '.join(excluded_columns))}",
                styles["Normal"],
            )
        )
    story.append(
        Paragraph(
            f"Summary statistics per feature, over the {len(df_orig)} sampled rows of each "
            "dataset (text columns are shown by their integer codes).",
            styles["Normal"],
        )
    )
    story.append(Paragraph("Original Data Summary:", styles["Heading2"]))
    story.append(describe_table(df_orig, styles))
    story.append(Paragraph("Synthetic Data Summary:", styles["Heading2"]))
    story.append(describe_table(df_syn, styles))
    story.append(PageBreak())

    # 2. Discriminative Measure
    disc = results["discriminative"]
    story.append(Paragraph("2. Discriminative Measure", styles["Heading1"]))
    story.append(
        Paragraph(
            "Classifiers are trained to tell original from synthetic records. Accuracy close "
            "to 0.5 means the synthetic data is hard to distinguish from the original "
            "(good: &le; 0.6, moderate: &le; 0.8).",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Mean accuracy: {disc['overall_accuracy']:.4f}</b>",
            styles["Normal"],
        )
    )
    story.append(grade_paragraph(disc["grade"], styles))
    for model, result in disc["models"].items():
        story.append(Paragraph(f"{model} Results:", styles["Heading2"]))
        story.append(Paragraph(f"Accuracy: {result['accuracy']:.4f}", styles["Normal"]))
        story.append(Paragraph("Classification Report:", styles["Normal"]))
        report_rows = [["", "precision", "recall", "f1-score", "support"]]
        for label, r in result["report"].items():
            if isinstance(r, dict):
                report_rows.append(
                    [
                        label,
                        f"{r['precision']:.2f}",
                        f"{r['recall']:.2f}",
                        f"{r['f1-score']:.2f}",
                        int(r["support"]),
                    ]
                )
        story.append(create_table(report_rows))
        story.append(Spacer(1, 18))

    story.append(create_plotly_image(plotly_discriminative_results(disc["models"])))
    story.append(PageBreak())

    # 3. Statistical Tests
    ks = results["ks"]
    story.append(Paragraph("3. Statistical Tests", styles["Heading1"]))
    story.append(Paragraph("Kolmogorov-Smirnov Test Results:", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Two-sample Kolmogorov-Smirnov test per feature. p &lt; {KS_ALPHA}: the "
            "distributions differ significantly. Effect size from the KS statistic D: small "
            "(D &lt; 0.1), moderate (D &lt; 0.3), large otherwise.",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"Features with a small difference: {ks['n_small']} of {len(ks['tests'])} "
            "(good: &ge; 80%, moderate: &ge; 50%)",
            styles["Normal"],
        )
    )
    story.append(grade_paragraph(ks["grade"], styles))
    story.append(Spacer(1, 12))

    ks_data = [["Feature", "KS Statistic", "p-value", "Significant", "Effect"]] + [
        [
            r["feature"],
            f"{r['statistic']:.4f}",
            f"{r['p_value']:.4f}",
            "yes" if r["different"] else "no",
            r["effect"],
        ]
        for r in ks["tests"]
    ]
    ks_table = create_table(ks_data)
    ks_table.setStyle(TableStyle([("FONTSIZE", (0, 1), (-1, -1), 8)]))
    story.append(ks_table)
    story.append(PageBreak())

    # 4. Privacy Measures
    story.append(Paragraph("4. Privacy Measures", styles["Heading1"]))

    dup = results["duplicates"]
    story.append(Paragraph("Duplicate Analysis:", styles["Heading2"]))
    story.append(
        Paragraph(
            "Synthetic records that are exact copies of an original record "
            "(good: &le; 1%, moderate: &le; 5%).",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"Number of duplicates: {dup['count']}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"Percentage of duplicates: {dup['percentage']:.2f}%",
            styles["Normal"],
        )
    )
    story.append(grade_paragraph(dup["grade"], styles))

    dcr = results["dcr"]
    story.append(
        Paragraph("Distance to Closest Record (DCR) Analysis:", styles["Heading2"])
    )
    story.append(
        Paragraph(
            f"Mean DCR: {dcr['mean']:.4f} (higher is more private; good: &ge; 1.0, "
            "moderate: &ge; 0.5, in raw feature units)",
            styles["Normal"],
        )
    )
    story.append(grade_paragraph(dcr["grade"], styles))
    story.append(create_plotly_image(plotly_dcr_histogram(dcr["values"])))

    story.append(
        Paragraph("k-anonymity Analysis (synthetic data):", styles["Heading2"])
    )

    k_anon = results["k_anonymity"]
    if k_anon:
        story.append(Paragraph("<b>Sensitive columns:</b>", styles["Normal"]))
        story.append(Spacer(1, 6))  # Add a small space after the heading
        # Create bullet list for sensitive columns
        for column in k_anon["columns"]:
            story.append(Paragraph(f"• {column}", styles["Normal"]))
        story.append(
            Paragraph(
                f"k-anonymity value: {k_anon['k']} (good: &ge; 5, moderate: &ge; 2)",
                styles["Normal"],
            )
        )
        story.append(grade_paragraph(k_anon["grade"], styles))
    else:
        story.append(Spacer(1, 18))
        story.append(
            Paragraph(
                "<b>No sensitive columns selected for k-anonymity analysis</b>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))

    mem = results["membership"]
    story.append(Paragraph("Membership Disclosure Analysis:", styles["Heading2"]))
    story.append(
        Paragraph(
            f"F1 score: {mem['f1_score']:.4f}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"F1 naive: {mem['f1_naive']:.4f}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"F1 relative: {mem['f_rel']:.4f} (higher means greater risk; good: &le; 0.05, "
            "moderate: &le; 0.15)",
            styles["Normal"],
        )
    )
    story.append(grade_paragraph(mem["grade"], styles))

    story.append(
        Paragraph("Attribute Disclosure Vulnerability Analysis:", styles["Heading2"])
    )
    ad = results["attribute_disclosure"]
    if ad:
        story.append(
            Paragraph(
                "A random forest trained on the synthetic data predicts the sensitive "
                "attribute from the quasi-identifiers. It is scored (macro one-vs-rest AUC) on "
                "the original records (members) and on the same records with the sensitive "
                "attribute shuffled (non-member baseline). Relative vulnerability = "
                "AUC(member) - AUC(non-member).",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 12))
        story.append(Paragraph("<b>QID columns:</b>", styles["Normal"]))
        story.append(Spacer(1, 6))
        # Create bullet list for QID columns
        for column in ad["qid_cols"]:
            story.append(Paragraph(f"• {column}", styles["Normal"]))

        story.append(Spacer(1, 18))  # Add a small space after the heading

        story.append(Paragraph("<b>Sensitive attribute:</b>", styles["Normal"]))
        story.append(Spacer(1, 6))  # Add a small space after the heading
        sensitive_text = ad["sensitive"]
        if ad["binned"]:
            sensitive_text += f" (binned into {ad['n_classes']} quantile classes)"
        else:
            sensitive_text += f" ({ad['n_classes']} classes)"
        story.append(Paragraph(sensitive_text, styles["Normal"]))

        story.append(Spacer(1, 18))
        story.append(
            Paragraph(
                "<b>Area under curve (AUC) for attribute disclosure</b>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))

        story.append(
            Paragraph(f"AUC for members: {ad['auc_member']:.4f}", styles["Normal"])
        )
        story.append(
            Paragraph(
                f"AUC for non-members: {ad['auc_nonmember']:.4f}", styles["Normal"]
            )
        )
        story.append(
            Paragraph(
                f"Relative vulnerability: {ad['relative_vulnerability']:.4f} "
                "(good: &le; 0.02, moderate: &le; 0.1)",
                styles["Normal"],
            )
        )
        story.append(grade_paragraph(ad["grade"], styles))
        story.append(create_plotly_image(plotly_attribute_disclosure(ad)))
    elif results["attribute_disclosure_skipped"]:
        skipped = results["attribute_disclosure_skipped"]
        story.append(Spacer(1, 18))
        story.append(
            Paragraph(
                "<b>Attribute disclosure vulnerability analysis was skipped:</b> "
                f"{escape(skipped['reason'])}.",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                f"QID columns: {escape(', '.join(skipped['qid_cols']))}",
                styles["Normal"],
            )
        )
        story.append(
            Paragraph(
                f"Sensitive attribute: {escape(skipped['sensitive'])}",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))
    else:
        story.append(Spacer(1, 18))
        story.append(
            Paragraph(
                "<b>No quasi-identifiers or sensitive attribute selected for attribute disclosure vulnerability analysis</b>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # 5. Correlation Analysis
    corr = results["correlation"]
    story.append(Paragraph("5. Correlation Analysis", styles["Heading1"]))
    if corr["summary"]:
        s = corr["summary"]
        story.append(
            Paragraph(
                f"Mean absolute correlation difference: {s['mean_abs']:.4f} "
                f"(largest: {s['max_abs']:.4f})",
                styles["Normal"],
            )
        )
        story.append(
            Paragraph(
                f"Feature pairs whose correlation differs by more than "
                f"{CORRELATION_LARGE_DIFF}: {s['n_large']} of {s['n_pairs']} "
                "(good: &le; 5%, moderate: &le; 20%)",
                styles["Normal"],
            )
        )
    story.append(grade_paragraph(corr["grade"], styles))
    fig_orig = plotly_correlation_heatmap(
        corr["original"], "Original Data Correlation", show_axis_labels=False
    )
    fig_syn = plotly_correlation_heatmap(
        corr["synthetic"], "Synthetic Data Correlation", show_axis_labels=False
    )
    fig_diff = plotly_correlation_heatmap(
        corr["difference"],
        "Correlation Difference (original - synthetic)",
        show_axis_labels=False,
    )

    for i, (title, fig) in enumerate(
        zip(["Original", "Synthetic", "Difference"], [fig_orig, fig_syn, fig_diff])
    ):
        story.append(Paragraph(f"{title} Data Correlation:", styles["Heading2"]))
        story.append(
            create_plotly_image(fig, plot_type="correlation")
        )  # Use correlation plot type for square aspect ratio
        if i < 2:  # Add page break after first two plots
            story.append(PageBreak())
    story.append(PageBreak())

    # 6. Dimensionality Reduction
    pca = results["pca"]
    story.append(Paragraph("6. Dimensionality Reduction", styles["Heading1"]))
    story.append(Paragraph("PCA Results:", styles["Heading2"]))

    story.append(
        Paragraph(
            f"Explained variance ratio: {np.round(pca['explained_variance'], 4)}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"Cumulative explained variance ratio: {np.round(np.cumsum(pca['explained_variance']), 4)}",
            styles["Normal"],
        )
    )

    story.append(create_plotly_image(plotly_pca(pca)))
    story.append(PageBreak())

    # 7. Feature Distributions
    story.append(Paragraph("7. Feature Distributions", styles["Heading1"]))

    hist_plots = [
        plotly_histogram(df_orig, df_syn, feature) for feature in features[:5]
    ]  # Limit to first 5 features

    for i, plot in enumerate(hist_plots):
        story.append(Paragraph(f"Histogram for Feature {i + 1}:", styles["Heading2"]))
        story.append(create_plotly_image(plot, plot_type="histogram"))
        story.append(PageBreak())

    # 8. Feature Relationships
    story.append(Paragraph("8. Feature Relationships", styles["Heading1"]))

    scatter_plots = [
        plotly_scatter(df_orig, df_syn, features[0], feature)
        for feature in features[1:4]
    ]

    for i, plot in enumerate(scatter_plots):
        story.append(Paragraph(f"Scatter Plot {i + 1}:", styles["Heading2"]))
        story.append(create_plotly_image(plot, plot_type="scatter"))
        story.append(PageBreak())

    # 9. Decision Tree Visualization
    story.append(Paragraph("9. Decision Tree Visualization", styles["Heading1"]))
    fig = plotly_decision_tree(df_orig, df_syn)
    story.append(create_image(fig))

    # Build the PDF
    doc.build(story)
    buffer.seek(0)
    return buffer

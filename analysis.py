import io

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import plotly.graph_objects as go

from visualization import (
    create_image,
    create_plotly_image,
    plotly_correlation_heatmap,
    plotly_decision_tree,
    plotly_discriminative_results,
    plotly_histogram,
    plotly_pca,
    plotly_scatter,
)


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


def compute_ks_statistic(df_orig, df_syn, column):
    statistic, p_value = ks_2samp(df_orig[column], df_syn[column])
    return statistic, p_value


def discriminative_measure(df_orig, df_syn):
    X = pd.concat([df_orig, df_syn])
    y = np.concatenate([np.ones(len(df_orig)), np.zeros(len(df_syn))])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            "accuracy": accuracy,
            "report": classification_report(y_test, y_pred),
        }

    return results


def dcr_analysis(df_orig, df_syn):
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(df_orig)
    distances, _ = nn.kneighbors(df_syn)
    dcr_values = distances.flatten()

    mean_dcr = np.mean(dcr_values)

    hist, bin_edges = np.histogram(dcr_values, bins=30)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=bin_edges[:-1],  # start of each bin
            y=hist,
            width=np.diff(bin_edges),  # bar widths
            marker_color="skyblue",
            opacity=0.8,
        )
    )

    fig.update_layout(
        title="Distribution of DCR Values",
        xaxis_title="DCR",
        yaxis_title="Frequency",
        bargap=0.05,
        height=600,  # PLOT_HEIGHT_LARGE
    )

    return dcr_values, mean_dcr, fig


def compute_duplicates(df_orig, df_syn):
    duplicates = df_syn[df_syn.isin(df_orig.to_dict("list")).all(axis=1)]
    return len(duplicates)


def compute_k_anonymity(df, sensitive_columns):
    return df.groupby(sensitive_columns).size().min()


# Additional privacy measures
def membership_disclosure_frel(df_orig, df_syn):
    # Label original as 1 (member), synthetic as 0 (non-member)
    X = pd.concat([df_orig, df_syn])
    y = np.concatenate([np.ones(len(df_orig)), np.zeros(len(df_syn))])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    f1 = f1_score(y_test, y_pred)

    # Naive baseline: F1 from always guessing the majority class
    p = y_test.mean()
    f1_naive = 2 * p / (1 + p) if p != 0 else 0

    f_rel = f1 - f1_naive
    return {"f1_score": f1, "f1_naive": f1_naive, "f_rel": f_rel}


def attribute_disclosure_vulnerability(df_orig, df_syn, qid_cols, ad_sensitive_column):
    """
    Dummy placeholder
    """
    # # Train on synthetic data
    # X_train = df_syn[qid_cols]
    # y_train = df_syn[ad_sensitive_column]

    # # Evaluate on original (members)
    # X_test_m = df_orig[qid_cols]
    # y_test_m = df_orig[ad_sensitive_column]

    # model = RandomForestClassifier(n_estimators=100, random_state=42)
    # model.fit(X_train, y_train)

    # y_pred_m = model.predict_proba(X_test_m)[:, 1]
    # auc_member = roc_auc_score(y_test_m, y_pred_m)

    # # Evaluate on holdout non-members (randomly permuted target)
    # df_holdout = df_orig.copy()
    # df_holdout[ad_sensitive_column] = np.random.permutation(
    #     df_holdout[ad_sensitive_column]
    # )
    # y_test_n = df_holdout[ad_sensitive_column]
    # y_pred_n = model.predict_proba(df_holdout[qid_cols])[:, 1]
    # auc_nonmember = roc_auc_score(y_test_n, y_pred_n)

    # rel_vuln = auc_member - auc_nonmember

    # # Plot comparison of AUCs
    # fig, ax = plt.subplots()
    # ax.bar(["Member", "Non-member"], [auc_member, auc_nonmember], color=["blue", "red"], alpha=0.6)
    # ax.set_ylim(0, 1)
    # ax.set_ylabel("AUC")
    # ax.set_title(f"AUC Comparison for Attribute Disclosure\nSensitive Attribute: {ad_sensitive_column}")
    # for i, auc in enumerate([auc_member, auc_nonmember]):
    #     ax.text(i, auc + 0.02, f"{auc:.2f}", ha='center', va='bottom')

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=["Member", "Non-member"],
            y=[0.5, 0.5],
            marker_color=["blue", "red"],
            opacity=0.6,
        )
    )

    fig.update_layout(
        yaxis=dict(range=[0, 1]),
        yaxis_title="AUC",
        title=f"AUC Comparison for Attribute Disclosure<br>Sensitive Attribute: {ad_sensitive_column}",
        height=400,  # PLOT_HEIGHT_SMALL
    )

    auc_member = 0.5
    auc_nonmember = 0.5
    relative_vulnerability = 0.4

    return auc_member, auc_nonmember, relative_vulnerability, fig


def generate_comprehensive_pdf_report(
    df_orig, df_syn, sensitive_columns=[], qid_cols=[], ad_sensitive_column=None
):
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
    story.append(Paragraph("Original Data Summary:", styles["Heading2"]))
    story.append(create_table(df_orig.describe()))
    story.append(Paragraph("Synthetic Data Summary:", styles["Heading2"]))
    story.append(create_table(df_syn.describe()))
    story.append(PageBreak())

    # 2. Discriminative Measure
    story.append(Paragraph("2. Discriminative Measure", styles["Heading1"]))
    disc_results = discriminative_measure(df_orig, df_syn)
    fig = plotly_discriminative_results(disc_results)
    for model, result in disc_results.items():
        story.append(Paragraph(f"{model} Results:", styles["Heading2"]))
        story.append(Paragraph(f"Accuracy: {result['accuracy']:.4f}", styles["Normal"]))
        story.append(Paragraph("Classification Report:", styles["Normal"]))
        story.append(Preformatted(result["report"], styles["Code"]))
        story.append(Spacer(1, 18))

    story.append(create_plotly_image(fig))
    story.append(PageBreak())

    # 3. Statistical Tests
    story.append(Paragraph("3. Statistical Tests", styles["Heading1"]))
    story.append(Paragraph("Kolmogorov-Smirnov Test Results:", styles["Heading2"]))

    ks_results = {
        feature: compute_ks_statistic(df_orig, df_syn, feature) for feature in features
    }

    ks_data = [["Feature", "KS Statistic", "p-value"]] + [
        [feature, f"{statistic:.4f}", f"{p_value:.4f}"]
        for feature, (statistic, p_value) in ks_results.items()
    ]
    story.append(create_table(ks_data))
    story.append(PageBreak())

    # 4. Privacy Measures
    dcr_values, mean_dcr, fig = dcr_analysis(df_orig, df_syn)
    n_duplicates = compute_duplicates(df_orig, df_syn)
    duplicate_percentage = (n_duplicates / len(df_syn)) * 100

    story.append(Paragraph("4. Privacy Measures", styles["Heading1"]))

    story.append(Paragraph("Duplicate Analysis:", styles["Heading2"]))
    story.append(
        Paragraph(
            f"Number of duplicates: {n_duplicates}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"Percentage of duplicates: {duplicate_percentage:.2f}%",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph("Distance to Closest Record (DCR) Analysis:", styles["Heading2"])
    )
    story.append(
        Paragraph(
            f"Mean DCR: {mean_dcr:.4f}",
            styles["Normal"],
        )
    )
    story.append(create_plotly_image(fig))

    story.append(Paragraph("k-anonymity Analysis:", styles["Heading2"]))

    if sensitive_columns:
        story.append(Paragraph("<b>Sensitive columns:</b>", styles["Normal"]))
        story.append(Spacer(1, 6))  # Add a small space after the heading
        # Create bullet list for sensitive columns
        for column in sensitive_columns:
            story.append(Paragraph(f"• {column}", styles["Normal"]))
        k_anonymity = compute_k_anonymity(df_orig, sensitive_columns)
        story.append(
            Paragraph(
                f"k-anonymity value: {k_anonymity}",
                styles["Normal"],
            )
        )
    else:
        story.append(Spacer(1, 18))
        story.append(
            Paragraph(
                "<b>No sensitive columns selected for k-anonymity analysis</b>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))

    story.append(Paragraph("Membership Disclosure Analysis:", styles["Heading2"]))
    membership_disclosure_frel_results = membership_disclosure_frel(df_orig, df_syn)
    story.append(
        Paragraph(
            f"F1 score: {membership_disclosure_frel_results['f1_score']:.4f}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"F1 naive: {membership_disclosure_frel_results['f1_naive']:.4f}",
            styles["Normal"],
        )
    )
    story.append(
        Paragraph(
            f"F1 relative: {membership_disclosure_frel_results['f_rel']:.4f}",
            styles["Normal"],
        )
    )

    story.append(
        Paragraph("Attribute Disclosure Vulnerability Analysis:", styles["Heading2"])
    )
    if qid_cols and ad_sensitive_column:
        story.append(Paragraph("<b>QID columns:</b>", styles["Normal"]))
        story.append(Spacer(1, 6))
        # Create bullet list for QID columns
        for column in qid_cols:
            story.append(Paragraph(f"• {column}", styles["Normal"]))

        story.append(Spacer(1, 18))  # Add a small space after the heading

        story.append(Paragraph("<b>Sensitive attribute:</b>", styles["Normal"]))
        story.append(Spacer(1, 6))  # Add a small space after the heading
        story.append(Paragraph(f"{ad_sensitive_column}", styles["Normal"]))
        auc_member, auc_nonmember, relative_vulnerability, fig = (
            attribute_disclosure_vulnerability(
                df_orig, df_syn, qid_cols, ad_sensitive_column
            )
        )

        story.append(Spacer(1, 18))
        story.append(
            Paragraph(
                "<b>Area under curve (AUC) for attribute disclosure</b>",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 6))

        story.append(Paragraph(f"AUC for members: {auc_member:.4f}", styles["Normal"]))
        story.append(
            Paragraph(f"AUC for non-members: {auc_nonmember:.4f}", styles["Normal"])
        )
        story.append(
            Paragraph(
                f"Relative vulnerability: {relative_vulnerability:.4f}",
                styles["Normal"],
            )
        )
        story.append(create_plotly_image(fig))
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
    story.append(Paragraph("5. Correlation Analysis", styles["Heading1"]))
    fig_orig = plotly_correlation_heatmap(
        df_orig, "Original Data Correlation", show_axis_labels=False
    )
    fig_syn = plotly_correlation_heatmap(
        df_syn, "Synthetic Data Correlation", show_axis_labels=False
    )
    fig_diff = plotly_correlation_heatmap(
        df_orig.corr() - df_syn.corr(), "Correlation Difference", show_axis_labels=False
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
    story.append(Paragraph("6. Dimensionality Reduction", styles["Heading1"]))
    story.append(Paragraph("PCA Results:", styles["Heading2"]))

    scaler = StandardScaler()
    pca = PCA(n_components=2)
    combined_data = pd.concat([df_orig, df_syn], axis=0)
    scaled_data = scaler.fit_transform(combined_data)
    pca_result = pca.fit_transform(scaled_data)

    story.append(
        Paragraph(
            f"Explained variance ratio: {pca.explained_variance_ratio_}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"Cumulative explained variance ratio: {np.cumsum(pca.explained_variance_ratio_)}",
            styles["Normal"],
        )
    )

    fig_pca = plotly_pca(df_orig, df_syn)
    story.append(create_plotly_image(fig_pca))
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

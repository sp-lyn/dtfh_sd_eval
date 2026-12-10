import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from reportlab.platypus import Image
from sklearn.tree import DecisionTreeClassifier, plot_tree

PLOT_HEIGHT_LARGE = 600
PLOT_HEIGHT_SMALL = 400
PLOT_HEIGHT_CORRELATION = 800


def plotly_histogram(df_orig, df_syn, column):
    # Shared bin edges for fair comparison
    combined_data = pd.concat([df_orig[column], df_syn[column]])
    bin_edges = np.histogram_bin_edges(combined_data.dropna(), bins=30)

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=df_orig[column],
            xbins={
                "start": bin_edges[0],
                "end": bin_edges[-1],
                "size": np.diff(bin_edges)[0],
            },
            opacity=0.5,
            marker_color="blue",
            name="Original",
        )
    )

    fig.add_trace(
        go.Histogram(
            x=df_syn[column],
            xbins={
                "start": bin_edges[0],
                "end": bin_edges[-1],
                "size": np.diff(bin_edges)[0],
            },
            opacity=0.5,
            marker_color="red",
            name="Synthetic",
        )
    )

    fig.update_layout(
        barmode="overlay",
        title=f"Histogram of {column}",
        xaxis_title=column,
        yaxis_title="Count",
        height=PLOT_HEIGHT_LARGE,
    )

    return fig


def plotly_discriminative_results(results):
    models = list(results.keys())
    accuracies = [result["accuracy"] for result in results.values()]
    colors = [
        "green" if acc <= 0.6 else "orange" if acc <= 0.8 else "red"
        for acc in accuracies
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=models,
            y=accuracies,
            marker_color=colors,
            text=[f"{acc:.2f}" for acc in accuracies],
            textposition="outside",
        )
    )

    fig.update_layout(
        title="Discriminative Measure Results",
        yaxis_title="Accuracy",
        xaxis_tickangle=45,
        height=PLOT_HEIGHT_SMALL,
    )

    return fig


def plotly_correlation_heatmap(corr, title, show_axis_labels=True):
    """Heatmap of a correlation matrix (or a difference of two correlation matrices)."""

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar={"title": "Correlation"},
            hoverongaps=True,
            showscale=True,
        )
    )

    # Configure axis settings based on show_axis_labels parameter
    xaxis_config = {
        "tickangle": 45,
        "showgrid": False,
        "zeroline": False,
        "showline": False,
        "ticks": "",
    }

    yaxis_config = {
        "autorange": "reversed",
        "showgrid": False,
        "zeroline": False,
        "showline": False,
        "ticks": "",
    }

    # Hide axis labels if requested
    if not show_axis_labels:
        xaxis_config.update({"showticklabels": False})
        yaxis_config.update({"showticklabels": False})

    fig.update_layout(
        title=title,
        xaxis=xaxis_config,
        yaxis=yaxis_config,
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=PLOT_HEIGHT_CORRELATION,
        # margin=dict(l=100, r=20, t=60, b=120),
        # height=700,
        # width=700
    )

    return fig


def plotly_pca(projection):
    """Scatter of the 2D PCA projection computed by analysis.compute_pca."""
    orig, syn = projection["original"], projection["synthetic"]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=orig[:, 0],
            y=orig[:, 1],
            mode="markers",
            name="Original",
            opacity=0.5,
            marker={"color": "blue"},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=syn[:, 0],
            y=syn[:, 1],
            mode="markers",
            name="Synthetic",
            opacity=0.5,
            marker={"color": "red"},
        )
    )

    fig.update_layout(
        title="PCA: Original vs Synthetic Data",
        xaxis_title="First Principal Component",
        yaxis_title="Second Principal Component",
        height=PLOT_HEIGHT_LARGE,
    )

    return fig


def plotly_dcr_histogram(dcr_values):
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
        height=PLOT_HEIGHT_LARGE,
    )

    return fig


def plotly_attribute_disclosure(result):
    aucs = [result["auc_member"], result["auc_nonmember"]]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=["Member (original records)", "Non-member (permuted)"],
            y=aucs,
            marker_color=["blue", "grey"],
            opacity=0.6,
            text=[f"{auc:.3f}" for auc in aucs],
            textposition="outside",
        )
    )

    fig.update_layout(
        yaxis={"range": [0, 1.1]},
        yaxis_title="AUC",
        title={
            "text": "AUC Comparison for Attribute Disclosure"
            f"<br><sup>Sensitive Attribute: {result['sensitive']}</sup>",
        },
        height=PLOT_HEIGHT_SMALL,
    )

    return fig


def plotly_scatter(df_orig, df_syn, x_col, y_col):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df_orig[x_col],
            y=df_orig[y_col],
            mode="markers",
            name="Original",
            opacity=0.5,
            marker={"color": "blue"},
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_syn[x_col],
            y=df_syn[y_col],
            mode="markers",
            name="Synthetic",
            opacity=0.5,
            marker={"color": "red"},
        )
    )

    fig.update_layout(
        title=f"Scatter Plot: {x_col} vs {y_col}",
        xaxis_title=x_col,
        yaxis_title=y_col,
        height=PLOT_HEIGHT_LARGE,
    )

    return fig


def plotly_decision_tree(df_orig, df_syn):
    """
    Not a plotly plot, but a matplotlib plot.
    """
    X = pd.concat([df_orig, df_syn], ignore_index=True)
    y = np.concatenate([np.ones(len(df_orig)), np.zeros(len(df_syn))])

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X, y)

    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        clf,
        filled=True,
        feature_names=X.columns,
        class_names=["Synthetic", "Original"],
        ax=ax,
    )
    plt.title("Decision Tree Visualization")

    return fig


def create_plotly_image(
    fig, width=None, height=None, aspect_ratio=None, plot_type="default"
):
    """
    Create a plotly image for embedding in a ReportLab PDF.

    The function automatically sizes plots to take the full available width of the PDF page
    (468 points for letter size with default margins) unless specific dimensions are provided.

    Args:
        fig: Plotly figure object
        width: Optional width in points. If None, uses full available page width
        height: Optional height in points. If None, calculated from width and aspect_ratio
        aspect_ratio: Width to height ratio. If None, uses default for plot_type
        plot_type: Type of plot ("default", "correlation", "histogram", "scatter", "wide")

    Usage Examples:
        # Automatic sizing with default aspect ratio (1.5)
        create_plotly_image(fig)

        # Automatic sizing with specific plot type
        create_plotly_image(fig, plot_type="correlation")  # Square aspect ratio
        create_plotly_image(fig, plot_type="histogram")    # 1.3 aspect ratio
        create_plotly_image(fig, plot_type="scatter")      # 1.2 aspect ratio
        create_plotly_image(fig, plot_type="wide")         # 2.0 aspect ratio

        # Custom aspect ratio with automatic width
        create_plotly_image(fig, aspect_ratio=1.8)

        # Explicit dimensions (overrides automatic sizing)
        create_plotly_image(fig, width=400, height=300)

    Returns:
        ReportLab Image object
    """
    # Use helper function to get optimal dimensions if not specified
    if width is None or height is None:
        auto_width, auto_height = get_plot_dimensions(plot_type, aspect_ratio)
        width = width or auto_width
        height = height or auto_height

    img_bytes = pio.to_image(fig, format="png", width=width, height=height, scale=2)
    img_buffer = io.BytesIO(img_bytes)
    return Image(img_buffer, width=width, height=height)


def create_image(plt_figure, width=None, height=None, aspect_ratio=1.5):
    """
    Create a matplotlib image for embedding in a ReportLab PDF.

    Args:
        plt_figure: Matplotlib figure object
        width: Optional width in points. If None, uses full available page width
        height: Optional height in points. If None, calculated from width and aspect_ratio
        aspect_ratio: Width to height ratio (default 1.5 for landscape orientation)

    Returns:
        ReportLab Image object
    """
    # Letter page size is 612 x 792 points
    # Default SimpleDocTemplate margins are 72 points (1 inch) on each side
    PAGE_WIDTH = 612
    DEFAULT_MARGIN = 72
    AVAILABLE_WIDTH = PAGE_WIDTH - (2 * DEFAULT_MARGIN)  # 468 points

    # Use full available width if not specified
    if width is None:
        width = AVAILABLE_WIDTH

    # Calculate height based on aspect ratio if not specified
    if height is None:
        height = int(width / aspect_ratio)

    img_data = io.BytesIO()
    plt_figure.savefig(img_data, format="png")
    img_data.seek(0)
    img = Image(img_data, width=width, height=height)
    return img


def get_plot_dimensions(plot_type="default", custom_aspect_ratio=None):
    """
    Get optimal plot dimensions for different plot types.

    Args:
        plot_type: Type of plot ("default", "correlation", "histogram", "scatter", "wide")
        custom_aspect_ratio: Override the default aspect ratio for the plot type

    Returns:
        tuple: (width, height) in points
    """
    # Letter page size is 612 x 792 points
    # Default SimpleDocTemplate margins are 72 points (1 inch) on each side
    PAGE_WIDTH = 612
    DEFAULT_MARGIN = 72
    AVAILABLE_WIDTH = PAGE_WIDTH - (2 * DEFAULT_MARGIN)  # 468 points

    # Define aspect ratios for different plot types
    aspect_ratios = {
        "default": 1.5,  # Standard landscape
        "correlation": 1.0,  # Square for correlation matrices
        "histogram": 1.3,  # Slightly wider for histograms
        "scatter": 1.2,  # Good for scatter plots
        "wide": 2.0,  # Wide for time series or distributions
    }

    aspect_ratio = custom_aspect_ratio or aspect_ratios.get(plot_type, 1.5)
    width = AVAILABLE_WIDTH
    height = int(width / aspect_ratio)

    return width, height

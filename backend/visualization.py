"""
visualization.py — Plotly figure builders for all chart types.

All functions return plotly.graph_objects.Figure objects.
No Streamlit imports. Consistent dark theme with warm copper/gold luxury palette.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# ─── Warm Copper & Champagne Gold Palette ─────────────────────────────────────
COLORS = {
    "primary": "#D4A853",
    "secondary": "#C89B65",
    "accent": "#5B8DEF",
    "success": "#4ADE80",
    "warning": "#FBBF24",
    "danger": "#F87171",
    "info": "#38BDF8",
}

PALETTE = [
    "#D4A853", "#C89B65", "#5B8DEF", "#4ADE80", "#FBBF24",
    "#F87171", "#A6624B", "#38BDF8", "#E5B869", "#8C503C",
]

DARK_TEMPLATE = "plotly_dark"


def _apply_theme(fig: go.Figure, title: str = None) -> go.Figure:
    """Apply consistent dark glass styling to a figure without header clutter."""
    layout_kwargs = dict(
        template=DARK_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#9DA3B4", size=12),
        margin=dict(l=24, r=24, t=24 if title else 16, b=24),
        hoverlabel=dict(
            bgcolor="#13172E",
            bordercolor="rgba(212, 168, 83, 0.3)",
            font_size=12,
            font_family="Inter, sans-serif",
            font_color="#FFFFFF",
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color="#FFFFFF", family="Inter, sans-serif"),
            x=0.02,
            xanchor="left",
        )
    else:
        layout_kwargs["title"] = None

    fig.update_layout(**layout_kwargs)
    return fig


def build_histogram(df: pd.DataFrame, col: str) -> go.Figure:
    """Build an interactive histogram for a numeric column."""
    fig = px.histogram(
        df, x=col, nbins=min(50, max(10, int(np.sqrt(len(df))))),
        color_discrete_sequence=[COLORS["primary"]],
        opacity=0.85,
    )
    fig.update_traces(
        marker_line_color=COLORS["secondary"],
        marker_line_width=1,
    )
    return _apply_theme(fig)


def build_boxplot(df: pd.DataFrame, col: str) -> go.Figure:
    """Build an interactive box plot for a numeric column."""
    fig = go.Figure()
    fig.add_trace(go.Box(
        y=df[col].dropna(),
        name=col,
        marker_color=COLORS["primary"],
        boxmean="sd",
        jitter=0.3,
        pointpos=-1.8,
        boxpoints="outliers",
        line=dict(color=COLORS["accent"]),
    ))
    return _apply_theme(fig)


def build_boxplot_with_outliers(
    df: pd.DataFrame, col: str,
    lower_bound: float, upper_bound: float
) -> go.Figure:
    """Build a box plot with outlier bounds highlighted."""
    fig = go.Figure()

    fig.add_trace(go.Box(
        y=df[col].dropna(),
        name=col,
        marker_color=COLORS["primary"],
        boxmean="sd",
        boxpoints="outliers",
        line=dict(color=COLORS["accent"]),
    ))

    fig.add_hline(y=lower_bound, line_dash="dash", line_color=COLORS["warning"],
                  annotation_text=f"Lower: {lower_bound:.2f}")
    fig.add_hline(y=upper_bound, line_dash="dash", line_color=COLORS["danger"],
                  annotation_text=f"Upper: {upper_bound:.2f}")

    return _apply_theme(fig)


def build_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Build an interactive correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(text="Need at least 2 numeric columns", showarrow=False,
                           font=dict(size=14, color="#9DA3B4"))
        return _apply_theme(fig)

    corr = numeric_df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale=[
            [0.0, "#F87171"],
            [0.25, "#FBBF24"],
            [0.5, "#13172E"],
            [0.75, "#C89B65"],
            [1.0, "#D4A853"],
        ],
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=11, color="white"),
        hoverongaps=False,
        colorbar=dict(title="Corr", title_font=dict(color="#9DA3B4")),
    ))

    return _apply_theme(fig)


def build_scatter(df: pd.DataFrame, col_x: str, col_y: str, color_col: str = None) -> go.Figure:
    """Build an interactive scatter plot."""
    fig = px.scatter(
        df, x=col_x, y=col_y, color=color_col,
        color_discrete_sequence=PALETTE,
        opacity=0.8,
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="rgba(255,255,255,0.3)")))
    return _apply_theme(fig)


def build_bar_chart(df: pd.DataFrame, col: str, top_n: int = 15) -> go.Figure:
    """Build a bar chart for categorical column value counts."""
    value_counts = df[col].value_counts().head(top_n)

    fig = go.Figure(data=go.Bar(
        x=value_counts.index.astype(str),
        y=value_counts.values,
        marker=dict(
            color=value_counts.values,
            colorscale=[[0, COLORS["primary"]], [1, COLORS["accent"]]],
            line=dict(width=0),
        ),
        text=value_counts.values,
        textposition="auto",
        textfont=dict(color="white"),
    ))

    return _apply_theme(fig)


def build_pie_chart(df: pd.DataFrame, col: str, top_n: int = 10) -> go.Figure:
    """Build a pie chart for categorical column (max top_n slices)."""
    value_counts = df[col].value_counts().head(top_n)

    if df[col].nunique() > top_n:
        other_count = df[col].value_counts().iloc[top_n:].sum()
        value_counts = pd.concat([value_counts, pd.Series({"Other": other_count})])

    fig = go.Figure(data=go.Pie(
        labels=value_counts.index.astype(str),
        values=value_counts.values,
        hole=0.45,
        marker=dict(colors=PALETTE[:len(value_counts)]),
        textinfo="percent+label",
        textfont=dict(size=11, color="white"),
        hoverinfo="label+value+percent",
    ))

    return _apply_theme(fig)


def build_missing_heatmap(df: pd.DataFrame) -> go.Figure:
    """Build a heatmap showing missing values pattern."""
    missing = df.isnull().astype(int)

    if len(missing) > 200:
        missing = missing.sample(200, random_state=42).sort_index()

    fig = go.Figure(data=go.Heatmap(
        z=missing.values,
        x=missing.columns.tolist(),
        y=[str(i) for i in missing.index],
        colorscale=[[0, "#13172E"], [1, "#F87171"]],
        showscale=True,
        colorbar=dict(
            title="",
            tickvals=[0, 1],
            ticktext=["Present", "Missing"],
            tickfont=dict(color="#9DA3B4"),
        ),
    ))

    fig.update_layout(
        xaxis=dict(tickangle=45),
        yaxis=dict(title="Row Index", showticklabels=False),
    )

    return _apply_theme(fig)


def build_missing_bar(df: pd.DataFrame) -> go.Figure:
    """Build a bar chart showing missing value counts per column."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)

    if len(missing) == 0:
        fig = go.Figure()
        fig.add_annotation(text="🎉 No missing values found!", showarrow=False,
                           font=dict(size=16, color=COLORS["success"]))
        return _apply_theme(fig)

    pct = (missing / len(df) * 100).round(1)
    colors = [COLORS["danger"] if p > 50 else COLORS["warning"] if p > 20 else COLORS["accent"]
              for p in pct.values]

    fig = go.Figure(data=go.Bar(
        x=missing.values,
        y=missing.index,
        orientation="h",
        marker=dict(color=colors),
        text=[f"{v} ({p}%)" for v, p in zip(missing.values, pct.values)],
        textposition="auto",
        textfont=dict(color="white"),
    ))

    fig.update_layout(xaxis_title="Missing Count", yaxis_title="")
    return _apply_theme(fig)


def build_dtype_chart(df: pd.DataFrame) -> go.Figure:
    """Build a donut chart showing data type distribution."""
    dtype_counts = df.dtypes.astype(str).value_counts()

    fig = go.Figure(data=go.Pie(
        labels=dtype_counts.index,
        values=dtype_counts.values,
        hole=0.5,
        marker=dict(colors=PALETTE[:len(dtype_counts)]),
        textinfo="label+value",
        textfont=dict(size=12, color="white"),
    ))

    return _apply_theme(fig)


def build_feature_importance(importances: pd.DataFrame) -> go.Figure:
    """Build a horizontal bar chart of feature importances."""
    fig = go.Figure(data=go.Bar(
        x=importances["Importance"].values,
        y=importances["Feature"].values,
        orientation="h",
        marker=dict(
            color=importances["Importance"].values,
            colorscale=[[0, COLORS["accent"]], [0.5, COLORS["secondary"]], [1, COLORS["primary"]]],
        ),
        text=[f"{v:.4f}" for v in importances["Importance"].values],
        textposition="auto",
        textfont=dict(color="white"),
    ))

    fig.update_layout(
        xaxis_title="Importance",
        yaxis_title="",
        yaxis=dict(autorange="reversed"),
    )
    return _apply_theme(fig)


def build_pairwise_scatter(df: pd.DataFrame, cols: list, color_col: str = None) -> go.Figure:
    """Build a scatter matrix for selected columns."""
    plot_df = df[cols].copy()
    if color_col and color_col in df.columns:
        plot_df[color_col] = df[color_col]

    fig = px.scatter_matrix(
        plot_df,
        dimensions=cols,
        color=color_col if color_col else None,
        color_discrete_sequence=PALETTE,
        opacity=0.6,
    )

    fig.update_traces(diagonal_visible=False, marker=dict(size=4))
    return _apply_theme(fig)

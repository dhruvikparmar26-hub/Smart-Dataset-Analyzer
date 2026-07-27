"""
charts.py — Charts tab: auto-generated visualizations, correlation analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
from frontend.utils import clean_html
from backend.visualization import (
    build_histogram, build_boxplot, build_correlation_heatmap,
    build_scatter, build_bar_chart, build_pie_chart, build_pairwise_scatter,
)
from backend.correlation import get_top_correlations, get_correlation_insights


def render_charts_tab(df: pd.DataFrame):
    """Render the Charts / Visualization tab."""

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # ─── Auto Charts ──────────────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header fade-in-up">
        <h3>📊 Numeric Distributions</h3>
    </div>
    """), unsafe_allow_html=True)

    if numeric_cols:
        selected_num_cols = st.multiselect(
            "Select numeric columns to visualize",
            options=numeric_cols,
            default=numeric_cols[:min(4, len(numeric_cols))],
            key="hist_col_select",
        )

        if selected_num_cols:
            cols_per_row = 2
            for i in range(0, len(selected_num_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, col_name in enumerate(selected_num_cols[i:i + cols_per_row]):
                    with row_cols[j]:
                        st.markdown(clean_html(f"""
                        <div class="chart-container">
                            <div class="chart-title">Distribution of {col_name}</div>
                            <div class="chart-desc">Histogram showing value frequency</div>
                        </div>
                        """), unsafe_allow_html=True)
                        fig = build_histogram(df, col_name)
                        fig.update_layout(height=340)
                        st.plotly_chart(fig, use_container_width=True, key=f"hist_{col_name}")

            # Box plots
            st.markdown(clean_html("""
            <div class="section-header">
                <h3>📦 Box Plots</h3>
            </div>
            """), unsafe_allow_html=True)

            for i in range(0, len(selected_num_cols), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for j, col_name in enumerate(selected_num_cols[i:i + cols_per_row]):
                    with row_cols[j]:
                        st.markdown(clean_html(f"""
                        <div class="chart-container">
                            <div class="chart-title">Box Plot — {col_name}</div>
                            <div class="chart-desc">Quartile distribution with outliers</div>
                        </div>
                        """), unsafe_allow_html=True)
                        fig = build_boxplot(df, col_name)
                        fig.update_layout(height=340)
                        st.plotly_chart(fig, use_container_width=True, key=f"box_{col_name}")
    else:
        st.info("No numeric columns found for distribution charts.")

    st.divider()

    # ─── Categorical Charts ───────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>🏷️ Categorical Distributions</h3>
    </div>
    """), unsafe_allow_html=True)

    if categorical_cols:
        selected_cat_cols = st.multiselect(
            "Select categorical columns",
            options=categorical_cols,
            default=categorical_cols[:min(4, len(categorical_cols))],
            key="cat_col_select",
        )

        if selected_cat_cols:
            for col_name in selected_cat_cols:
                unique_count = df[col_name].nunique()
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(clean_html(f"""
                    <div class="chart-container">
                        <div class="chart-title">Value Counts — {col_name}</div>
                        <div class="chart-desc">Top categories by frequency</div>
                    </div>
                    """), unsafe_allow_html=True)
                    fig = build_bar_chart(df, col_name)
                    fig.update_layout(height=340)
                    st.plotly_chart(fig, use_container_width=True, key=f"bar_{col_name}")
                with c2:
                    if unique_count <= 15:
                        st.markdown(clean_html(f"""
                        <div class="chart-container">
                            <div class="chart-title">Distribution — {col_name}</div>
                            <div class="chart-desc">Proportional breakdown</div>
                        </div>
                        """), unsafe_allow_html=True)
                        fig = build_pie_chart(df, col_name)
                        fig.update_layout(height=340)
                        st.plotly_chart(fig, use_container_width=True, key=f"pie_{col_name}")
                    else:
                        st.info(f"Too many categories ({unique_count}) for pie chart. Showing bar chart only.")
    else:
        st.info("No categorical columns found.")

    st.divider()

    # ─── Scatter Plots ────────────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>🔵 Scatter Plots</h3>
    </div>
    """), unsafe_allow_html=True)

    if len(numeric_cols) >= 2:
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            x_col = st.selectbox("X axis", options=numeric_cols, index=0, key="scatter_x")
        with sc2:
            y_default = 1 if len(numeric_cols) > 1 else 0
            y_col = st.selectbox("Y axis", options=numeric_cols, index=y_default, key="scatter_y")
        with sc3:
            color_options = ["None"] + categorical_cols
            color_col = st.selectbox("Color by", options=color_options, key="scatter_color")

        if x_col and y_col:
            color = color_col if color_col != "None" else None
            st.markdown(clean_html(f"""
            <div class="chart-container">
                <div class="chart-title">{x_col} vs {y_col}</div>
                <div class="chart-desc">Scatter plot showing relationship between variables</div>
            </div>
            """), unsafe_allow_html=True)
            fig = build_scatter(df, x_col, y_col, color)
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True, key="scatter_main")

        # Pairwise scatter matrix
        if len(numeric_cols) >= 3:
            with st.expander("🔍 Pairwise Scatter Matrix", expanded=False):
                max_cols = min(6, len(numeric_cols))
                pair_cols = st.multiselect(
                    "Select columns for scatter matrix (max 6)",
                    options=numeric_cols,
                    default=numeric_cols[:max_cols],
                    max_selections=6,
                    key="pair_cols",
                )
                if len(pair_cols) >= 2:
                    fig = build_pairwise_scatter(df, pair_cols)
                    fig.update_layout(height=550)
                    st.plotly_chart(fig, use_container_width=True, key="pair_scatter")
    else:
        st.info("Need at least 2 numeric columns for scatter plots.")

    st.divider()

    # ─── Correlation Analysis ─────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>🔗 Correlation Analysis</h3>
    </div>
    """), unsafe_allow_html=True)

    if len(numeric_cols) >= 2:
        st.markdown(clean_html("""
        <div class="chart-container">
            <div class="chart-title">Correlation Heatmap</div>
            <div class="chart-desc">Pearson correlation between all numeric features</div>
        </div>
        """), unsafe_allow_html=True)
        fig = build_correlation_heatmap(df)
        fig.update_layout(height=max(380, 45 * len(numeric_cols)))
        st.plotly_chart(fig, use_container_width=True, key="corr_heatmap")

        st.markdown(clean_html("""
        <div class="section-header">
            <h3>🏆 Top Correlated Pairs</h3>
        </div>
        """), unsafe_allow_html=True)
        if "top_correlations" not in st.session_state or st.session_state["top_correlations"] is None:
            st.session_state["top_correlations"] = get_top_correlations(df, n=15)
        top_corr = st.session_state["top_correlations"]

        if top_corr is not None and not top_corr.empty:
            st.dataframe(top_corr, use_container_width=True,
                         height=min(360, 50 + 35 * len(top_corr)))

        insights = get_correlation_insights(df)
        if insights["high_positive"]:
            st.markdown(clean_html("""
            <div class="section-header">
                <h3>⚠️ Multicollinearity Warnings</h3>
            </div>
            """), unsafe_allow_html=True)
            for f1, f2, val in insights["high_positive"]:
                st.warning(f"**{f1}** and **{f2}** are highly correlated ({val:.3f}) — "
                          f"consider dropping one for ML models.")

        if insights["high_negative"]:
            st.markdown(clean_html("""
            <div class="section-header">
                <h3>📉 Strong Negative Correlations</h3>
            </div>
            """), unsafe_allow_html=True)
            for f1, f2, val in insights["high_negative"]:
                st.info(f"**{f1}** and **{f2}** have strong negative correlation ({val:.3f})")
    else:
        st.info("Need at least 2 numeric columns for correlation analysis.")

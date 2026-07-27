"""
data_quality.py — Data Quality tab: missing values, outliers, duplicates, cleaning.
"""

import streamlit as st
import pandas as pd
from frontend.utils import clean_html
from backend.preprocessing import get_missing_analysis, suggest_cleaning, apply_cleaning
from backend.outliers import get_outlier_summary, detect_iqr
from backend.visualization import build_missing_heatmap, build_missing_bar, build_boxplot_with_outliers


def render_data_quality_tab(df: pd.DataFrame):
    """Render the Data Quality tab."""

    # ─── Missing Values Section ───────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header fade-in-up">
        <h3>❓ Missing Values Analysis</h3>
    </div>
    """), unsafe_allow_html=True)

    # Compute missing analysis (cached)
    if "missing_analysis" not in st.session_state or st.session_state["missing_analysis"] is None:
        st.session_state["missing_analysis"] = get_missing_analysis(df)
    missing_df = st.session_state["missing_analysis"]

    total_missing = missing_df["Missing Count"].sum()
    cols_with_missing = (missing_df["Missing Count"] > 0).sum()
    total_cells = df.shape[0] * df.shape[1]

    # Summary metrics
    m1, m2, m3 = st.columns(3)
    completeness = round((1 - total_missing / total_cells) * 100, 1) if total_cells > 0 else 100

    metrics = [
        ("🔢", "Total Missing Cells", f"{total_missing:,}",
         f"{round(total_missing/total_cells*100, 1)}% of all cells" if total_cells > 0 else "0%"),
        ("📋", "Columns with Missing", f"{cols_with_missing}",
         f"out of {df.shape[1]} columns"),
        ("✅", "Data Completeness", f"{completeness}%", None),
    ]

    for col, (icon, label, value, delta) in zip([m1, m2, m3], metrics):
        with col:
            delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ''
            st.markdown(clean_html(f"""
            <div class="metric-card fade-in-up">
                <div class="metric-label">{icon} {label}</div>
                <div class="metric-value">{value}</div>
                {delta_html}
            </div>
            """), unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Charts
    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown(clean_html("""
        <div class="chart-container">
            <div class="chart-title">Missing Values by Column</div>
            <div class="chart-desc">Bar chart showing missing count per column</div>
        </div>
        """), unsafe_allow_html=True)
        fig_bar = build_missing_bar(df)
        fig_bar.update_layout(height=360)
        st.plotly_chart(fig_bar, use_container_width=True, key="missing_bar")

    with chart2:
        st.markdown(clean_html("""
        <div class="chart-container">
            <div class="chart-title">Missing Values Pattern</div>
            <div class="chart-desc">Heatmap showing missing data distribution</div>
        </div>
        """), unsafe_allow_html=True)
        fig_heatmap = build_missing_heatmap(df)
        fig_heatmap.update_layout(height=360)
        st.plotly_chart(fig_heatmap, use_container_width=True, key="missing_heatmap")

    # Missing value table
    if cols_with_missing > 0:
        st.markdown(clean_html("""
        <div class="section-header">
            <h3>📋 Per-Column Missing Details</h3>
        </div>
        """), unsafe_allow_html=True)
        missing_only = missing_df[missing_df["Missing Count"] > 0].reset_index(drop=True)
        st.dataframe(missing_only, use_container_width=True, height=min(360, 50 + 35 * len(missing_only)))
    else:
        st.success("🎉 No missing values found! Your dataset is 100% complete.")

    st.divider()

    # ─── Outlier Detection Section ────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>📊 Outlier Detection</h3>
    </div>
    """), unsafe_allow_html=True)

    if "outlier_summary" not in st.session_state or st.session_state["outlier_summary"] is None:
        st.session_state["outlier_summary"] = get_outlier_summary(df)
    outlier_df = st.session_state["outlier_summary"]

    if outlier_df.empty:
        st.info("No numeric columns found for outlier detection.")
    else:
        st.dataframe(outlier_df, use_container_width=True, height=min(360, 50 + 35 * len(outlier_df)))

        st.markdown(clean_html("""
        <div class="section-header">
            <h3>🔍 Explore Outliers by Column</h3>
        </div>
        """), unsafe_allow_html=True)
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        if numeric_cols:
            selected_col = st.selectbox(
                "Select column to visualize outliers",
                options=numeric_cols,
                key="outlier_col_select"
            )

            if selected_col:
                iqr_result = detect_iqr(df, selected_col)
                if iqr_result["lower_bound"] is not None:
                    st.markdown(clean_html("""
                    <div class="chart-container">
                        <div class="chart-title">Outlier Box Plot</div>
                        <div class="chart-desc">Interactive box plot with lower and upper IQR bounds</div>
                    </div>
                    """), unsafe_allow_html=True)
                    fig = build_boxplot_with_outliers(
                        df, selected_col,
                        iqr_result["lower_bound"],
                        iqr_result["upper_bound"]
                    )
                    fig.update_layout(height=360)
                    st.plotly_chart(fig, use_container_width=True, key="outlier_boxplot")

                    # Outlier details
                    d1, d2, d3, d4 = st.columns(4)
                    outlier_metrics = [
                        ("🎯", "IQR Outliers", str(iqr_result["outlier_count"])),
                        ("📊", "Outlier %", f"{iqr_result['outlier_pct']}%"),
                        ("⬇️", "Lower Bound", f"{iqr_result['lower_bound']:.2f}"),
                        ("⬆️", "Upper Bound", f"{iqr_result['upper_bound']:.2f}"),
                    ]
                    for col, (icon, label, val) in zip([d1, d2, d3, d4], outlier_metrics):
                        with col:
                            st.markdown(clean_html(f"""
                            <div class="metric-card">
                                <div class="metric-label">{icon} {label}</div>
                                <div class="metric-value" style="font-size: 1.4rem;">{val}</div>
                            </div>
                            """), unsafe_allow_html=True)

    st.divider()

    # ─── Duplicate Detection ─────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>🔁 Duplicate Rows</h3>
    </div>
    """), unsafe_allow_html=True)

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        st.warning(f"Found **{dup_count:,}** duplicate rows ({round(dup_count/len(df)*100, 1)}%)")
        with st.expander("👀 View Duplicate Rows", expanded=False):
            st.dataframe(df[df.duplicated(keep=False)].head(100), use_container_width=True)
    else:
        st.success("✅ No duplicate rows found!")

    st.divider()

    # ─── Cleaning Suggestions ─────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>🧹 Data Cleaning Suggestions</h3>
    </div>
    """), unsafe_allow_html=True)

    if "cleaning_suggestions" not in st.session_state or st.session_state["cleaning_suggestions"] is None:
        st.session_state["cleaning_suggestions"] = suggest_cleaning(df)
    suggestions = st.session_state["cleaning_suggestions"]

    if not suggestions:
        st.success("✅ Dataset looks clean! No major issues detected.")
    else:
        for i, sug in enumerate(suggestions):
            severity_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(sug["severity"], "⚪")
            with st.expander(f"{severity_icon} {sug['description']}", expanded=False):
                st.markdown(f"""
                - **Type**: {sug['type']}
                - **Column**: `{sug['column']}`
                - **Severity**: {sug['severity'].upper()}
                - **Suggested Action**: `{sug['action']}`
                """)

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        col_btn1, col_btn2 = st.columns(2)

        with col_btn1:
            if st.button("🧹 Apply All Cleaning Suggestions", use_container_width=True, key="apply_clean"):
                try:
                    cleaned_df = apply_cleaning(df, suggestions)
                    st.session_state["cleaned_df"] = cleaned_df
                    st.success(f"✅ Cleaning applied! Rows: {len(df)} → {len(cleaned_df)}, "
                              f"Cols: {df.shape[1]} → {cleaned_df.shape[1]}")
                except Exception as e:
                    st.error(f"❌ Error during cleaning: {str(e)}")

        with col_btn2:
            if "cleaned_df" in st.session_state and st.session_state["cleaned_df"] is not None:
                cleaned_csv = st.session_state["cleaned_df"].to_csv(index=False)
                st.download_button(
                    "📥 Download Cleaned Dataset",
                    data=cleaned_csv,
                    file_name="cleaned_dataset.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="download_cleaned",
                )

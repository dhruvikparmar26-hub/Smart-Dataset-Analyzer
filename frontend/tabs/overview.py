"""
overview.py — Overview page: hero banner, metrics, dataset summary,
column types donut, data quality overview, quick start guide.
"""

import streamlit as st
import pandas as pd
import os
import plotly.graph_objects as go
from frontend.utils import clean_html
from backend.preprocessing import get_overview, get_column_stats, load_csv, compute_file_hash
from backend.outliers import get_outlier_summary

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sample_datasets")


def render_overview_tab(df: pd.DataFrame):
    """Render the full Overview dashboard page."""

    # Compute overview (cached in session state)
    if "overview" not in st.session_state or st.session_state["overview"] is None:
        st.session_state["overview"] = get_overview(df)
    overview = st.session_state["overview"]

    if "column_stats" not in st.session_state or st.session_state["column_stats"] is None:
        st.session_state["column_stats"] = get_column_stats(df)

    # ═══════════════════════════════════════════════════════════════
    # HERO BANNER
    # ═══════════════════════════════════════════════════════════════
    st.markdown(clean_html("""
    <div class="hero-banner fade-in-up">
        <div class="hero-inner">
            <div class="hero-icon-wrap">🔬</div>
            <div class="hero-text">
                <h1>Smart Dataset Explorer</h1>
                <p>
                    Upload any CSV dataset and get instant automated analysis:
                    data quality assessment, interactive visualizations, ML recommendations,
                    and AI-powered business insights.
                </p>
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)

    # Hero Action Buttons
    col_b1, col_b2, _ = st.columns([1.2, 1.2, 3])
    with col_b1:
        if st.button("📁 Upload Dataset", key="hero_upload_btn", type="primary", use_container_width=True):
            st.toast("👈 Drag & drop a CSV file or choose a sample dataset in the sidebar!", icon="📁")

    with col_b2:
        if st.button("🔍 View Demo", key="hero_demo_btn", use_container_width=True):
            demo_path = os.path.join(SAMPLE_DIR, "titanic.csv")
            if os.path.exists(demo_path):
                try:
                    with open(demo_path, "rb") as f:
                        file_bytes = f.read()
                    st.session_state["df"] = load_csv(file_bytes, "titanic.csv")
                    st.session_state["file_hash"] = compute_file_hash(file_bytes)
                    st.session_state["source_name"] = "titanic.csv (Demo)"
                    st.toast("🚀 Demo dataset (titanic.csv) loaded successfully!", icon="✅")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading demo: {e}")

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # TOP METRIC CARDS (5 columns)
    # ═══════════════════════════════════════════════════════════════
    m1, m2, m3, m4, m5 = st.columns(5)

    # Compute helpful sub-text
    total_cells = overview["rows"] * overview["cols"]
    dup_pct = round(overview["duplicate_count"] / overview["rows"] * 100, 2) if overview["rows"] > 0 else 0

    metrics = [
        (m1, "📊", "rgba(108,92,231,0.15)", "Total Rows",     f"{overview['rows']:,}",             None),
        (m2, "📐", "rgba(56,189,248,0.15)",  "Total Columns",  str(overview["cols"]),                None),
        (m3, "💾", "rgba(74,222,128,0.15)",   "Memory Usage",   f"{overview['memory_mb']} MB",       None),
        (m4, "🔁", "rgba(251,191,36,0.15)",   "Duplicates",     f"{overview['duplicate_count']:,}",  f"{dup_pct}% of rows"),
        (m5, "❓", "rgba(248,113,113,0.15)",  "Missing Values", f"{overview['missing_pct']}%",       f"across {overview['cols']} columns"),
    ]

    for col, icon, bg_color, label, value, sub in metrics:
        with col:
            sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ''
            st.markdown(clean_html(f"""
            <div class="dash-metric fade-in-up">
                <div class="icon-circle" style="background: {bg_color};">{icon}</div>
                <div class="metric-info">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    {sub_html}
                </div>
            </div>
            """), unsafe_allow_html=True)

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # THREE DASHBOARD CARDS ROW
    # ═══════════════════════════════════════════════════════════════
    c1, c2, c3 = st.columns(3)

    # ─── Card 1: Dataset Summary ──────────────────────────────────
    with c1:
        total_missing = int(overview["missing_pct"] / 100 * total_cells) if total_cells > 0 else 0
        missing_pct_str = f"{overview['missing_pct']}%"
        dup_pct_str = f"{dup_pct}%"

        summary_items = [
            ("#6C5CE7", "Rows",           f"{overview['rows']:,}"),
            ("#38BDF8", "Columns",        str(overview["cols"])),
            ("#4ADE80", "Memory Usage",   f"{overview['memory_mb']} MB"),
            ("#FBBF24", "Missing Values", f"{total_missing:,} ({missing_pct_str})"),
            ("#F87171", "Duplicates",     f"{overview['duplicate_count']:,} ({dup_pct_str})"),
        ]

        rows_html = ""
        for color, label, value in summary_items:
            rows_html += f'<div class="summary-row"><div class="row-left"><div class="row-dot" style="background: {color};"></div><span class="row-label">{label}</span></div><span class="row-value">{value}</span></div>'

        st.markdown(clean_html(f"""
        <div class="dash-card fade-in-up">
            <div class="dash-card-header">
                <h4>📋 Dataset Summary</h4>
            </div>
            {rows_html}
        </div>
        """), unsafe_allow_html=True)

    # ─── Card 2: Column Types (Donut Chart) ───────────────────────
    with c2:
        n_numeric = len(overview["numeric_cols"])
        n_categorical = len(overview["categorical_cols"])
        n_datetime = len(overview["datetime_cols"])
        n_bool = len(overview["bool_cols"])
        n_other = overview["cols"] - n_numeric - n_categorical - n_datetime - n_bool
        if n_other < 0:
            n_other = 0

        type_labels = []
        type_values = []
        type_colors = []

        type_data = [
            ("Numeric",     n_numeric,     "#6C5CE7"),
            ("Categorical", n_categorical, "#38BDF8"),
            ("Datetime",    n_datetime,    "#4ADE80"),
            ("Boolean",     n_bool,        "#FBBF24"),
            ("Text",        n_other,       "#06B6D4"),
        ]

        for name, count, color in type_data:
            if count > 0:
                type_labels.append(name)
                type_values.append(count)
                type_colors.append(color)

        # Build legend HTML
        legend_html = ""
        for name, count, color in type_data:
            if count > 0:
                pct = round(count / overview["cols"] * 100, 1) if overview["cols"] > 0 else 0
                legend_html += f'<div class="legend-item"><div class="legend-dot" style="background: {color};"></div><span class="legend-label">{name}</span><span class="legend-value">{count} ({pct}%)</span></div>'

        st.markdown(clean_html("""
        <div class="dash-card fade-in-up">
            <div class="dash-card-header">
                <h4>📊 Column Types</h4>
                <span class="view-link">View All</span>
            </div>
        </div>
        """), unsafe_allow_html=True)

        # Plotly donut chart
        if type_values:
            fig = go.Figure(data=[go.Pie(
                labels=type_labels,
                values=type_values,
                hole=0.7,
                marker_colors=type_colors,
                textinfo='none',
                hovertemplate='%{label}: %{value} (%{percent})<extra></extra>',
                sort=False,
            )])
            fig.update_layout(
                showlegend=False,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=5, r=5, t=5, b=5),
                height=180,
                annotations=[dict(
                    text=f"<b>{overview['cols']}</b><br><span style='font-size:11px;color:#8B8FA3'>Total</span>",
                    x=0.5, y=0.5, font_size=20, font_color='white',
                    showarrow=False,
                )],
            )

            dcol1, dcol2 = st.columns([1, 1])
            with dcol1:
                st.plotly_chart(fig, use_container_width=True, key="donut_chart")
            with dcol2:
                st.markdown(clean_html(f'<div class="donut-legend" style="padding-top: 10px;">{legend_html}</div>'), unsafe_allow_html=True)

    # ─── Card 3: Data Quality Overview ────────────────────────────
    with c3:
        completeness = round((1 - overview["missing_pct"] / 100) * 100, 1) if overview["missing_pct"] else 100
        uniqueness = round((1 - dup_pct / 100) * 100, 1)

        type_counts = [n_numeric, n_categorical, n_datetime, n_bool]
        non_zero_types = sum(1 for t in type_counts if t > 0)
        consistency = round(max(60, 100 - (non_zero_types - 1) * 8), 1)

        if "outlier_summary" in st.session_state and st.session_state["outlier_summary"] is not None:
            outlier_df = st.session_state["outlier_summary"]
            if not outlier_df.empty and "Outlier %" in outlier_df.columns:
                avg_outlier_pct = outlier_df["Outlier %"].str.rstrip('%').astype(float).mean()
                validity = round(max(50, 100 - avg_outlier_pct * 2), 1)
            else:
                validity = 85.0
        else:
            validity = 85.0

        overall_score = int(round((completeness + uniqueness + consistency + validity) / 4))

        if overall_score >= 80:
            q_label = "Good Quality"
            q_color = "#4ADE80"
            q_desc = "Your dataset quality score is good. Keep it up!"
        elif overall_score >= 60:
            q_label = "Fair Quality"
            q_color = "#FBBF24"
            q_desc = "Some areas need improvement. Check data quality tab."
        else:
            q_label = "Needs Attention"
            q_color = "#F87171"
            q_desc = "Several quality issues detected. Review and clean."

        ring_bg = f"conic-gradient({q_color} 0% {overall_score}%, rgba(99,102,241,0.1) {overall_score}% 100%)"

        bars_html = ""
        quality_bars = [
            ("Completeness", completeness, "#6C5CE7"),
            ("Consistency",  consistency,  "#38BDF8"),
            ("Validity",     validity,     "#4ADE80"),
            ("Uniqueness",   uniqueness,   "#F87171"),
        ]
        for bar_label, bar_val, bar_color in quality_bars:
            bars_html += f'<div class="quality-bar-row"><span class="bar-label">{bar_label}</span><div class="bar-track"><div class="bar-fill" style="width: {bar_val}%; background: {bar_color};"></div></div><span class="bar-pct">{bar_val:.0f}%</span></div>'

        st.markdown(clean_html(f"""
        <div class="dash-card fade-in-up">
            <div class="dash-card-header">
                <h4>🛡️ Data Quality Overview</h4>
                <span class="view-link">View Details</span>
            </div>
            <div class="quality-wrapper">
                <div class="quality-score-circle">
                    <div class="quality-score-ring" style="background: {ring_bg};">
                        <div class="quality-score-inner">
                            <span class="score-num">{overall_score}</span>
                            <span class="score-total">/100</span>
                        </div>
                    </div>
                </div>
                <div class="quality-right">
                    <div class="quality-label-badge">
                        <div class="dot" style="background: {q_color};"></div>
                        <span style="color: {q_color};">{q_label}</span>
                    </div>
                    <div class="quality-desc">{q_desc}</div>
                    {bars_html}
                </div>
            </div>
        </div>
        """), unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # QUICK START GUIDE (Interactive Navigation Cards)
    # ═══════════════════════════════════════════════════════════════
    st.markdown(clean_html("""
    <div class="section-header fade-in-up">
        <h3>⚡ Quick Start Guide</h3>
    </div>
    """), unsafe_allow_html=True)

    q1, q2, q3, q4, q5 = st.columns(5)
    guides = [
        ("📁", "Upload Dataset",  "Upload CSV file in sidebar", None),
        ("📋", "Explore Overview", "Dataset summary & preview", "Overview"),
        ("🔍", "Check Quality",    "Missing & outlier metrics", "Data Quality"),
        ("📊", "Visualize Data",   "Interactive Plotly charts", "Charts"),
        ("🧠", "Get AI Insights",  "Gemini-powered insights",   "AI Insights"),
    ]

    for col, (icon, title, desc, page_target) in zip([q1, q2, q3, q4, q5], guides):
        with col:
            st.markdown(clean_html(f"""
            <div class="qs-card">
                <div class="qs-icon">{icon}</div>
                <h5>{title}</h5>
                <p>{desc}</p>
            </div>
            """), unsafe_allow_html=True)

            if page_target and st.button(f"Go to {title.split()[1]}", key=f"qs_btn_{page_target}", use_container_width=True):
                st.session_state["current_page"] = page_target
                st.rerun()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # DATA PREVIEW (expandable)
    # ═══════════════════════════════════════════════════════════════
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>👁️ Data Preview</h3>
    </div>
    """), unsafe_allow_html=True)

    preview_rows = st.slider("Rows to preview", min_value=5, max_value=min(200, len(df)),
                              value=min(20, len(df)), step=5, key="preview_slider")

    col_left, _ = st.columns([1, 1])
    with col_left:
        view_option = st.radio("View", ["Head", "Tail", "Random Sample"],
                               horizontal=True, key="view_option")

    if view_option == "Head":
        preview_df = df.head(preview_rows)
    elif view_option == "Tail":
        preview_df = df.tail(preview_rows)
    else:
        preview_df = df.sample(min(preview_rows, len(df)), random_state=42)

    st.dataframe(preview_df, use_container_width=True, height=360)

    # Column Statistics (expandable)
    col_stats = st.session_state.get("column_stats")
    if col_stats is not None:
        st.markdown(clean_html("""
        <div class="section-header">
            <h3>📈 Column Statistics</h3>
        </div>
        """), unsafe_allow_html=True)
        with st.expander("🔍 View Detailed Column Statistics", expanded=False):
            st.dataframe(col_stats, use_container_width=True, height=360)

    # Numeric Summary
    numeric_cols = overview["numeric_cols"]
    if numeric_cols:
        st.markdown(clean_html("""
        <div class="section-header">
            <h3>🔢 Numeric Summary</h3>
        </div>
        """), unsafe_allow_html=True)
        with st.expander("📊 View Numeric Summary (describe)", expanded=False):
            st.dataframe(df[numeric_cols].describe().round(3), use_container_width=True)

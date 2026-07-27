"""
sidebar.py — Modern SaaS-style Sidebar Navigation matching exact reference design
"""

import streamlit as st
import os
from frontend.utils import clean_html
from backend.preprocessing import load_csv, compute_file_hash


SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_datasets")

NAV_ITEMS = [
    ("📄", "Overview"),
    ("🛡️", "Data Quality"),
    ("📊", "Charts"),
    ("🧩", "ML Recommendations"),
    ("💡", "AI Insights"),
]


def render_sidebar() -> str:
    """Render modern sidebar matching exact reference screenshot."""
    with st.sidebar:
        # ─── Header matching screenshot ───────────────────────────
        st.markdown(clean_html("""
        <div style="text-align: center; padding: 16px 0 20px 0;">
            <div style="font-size: 3.5rem; margin-bottom: 8px;
                        filter: drop-shadow(0 6px 20px rgba(200, 155, 101, 0.4));">🔬</div>
            <h2 style="
                color: #FFFFFF !important;
                font-weight: 700 !important;
                margin: 0;
                font-size: 1.4rem !important;
                letter-spacing: -0.01em;
                line-height: 1.2;
            ">Smart Dataset<br>Explorer</h2>
            <p style="color: #C89B65; font-size: 0.68rem; margin-top: 8px;
                      letter-spacing: 0.14em; text-transform: uppercase; font-weight: 600;">
                AI-Powered Data Analysis
            </p>
        </div>
        """), unsafe_allow_html=True)

        st.divider()

        # ─── Navigation Cards matching screenshot ─────────────────
        current_page = st.session_state.get("current_page", "Overview")

        for icon, page_name in NAV_ITEMS:
            is_active = (page_name == current_page)
            wrapper_class = "nav-btn-active" if is_active else "nav-btn"

            st.markdown(f'<div class="{wrapper_class}">', unsafe_allow_html=True)
            # Render button with icon, page name, and right arrow ›
            if st.button(
                f"{icon}   {page_name}   ›",
                key=f"nav_btn_{page_name}",
                use_container_width=True,
            ):
                st.session_state["current_page"] = page_name
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        st.divider()

        # ─── Upload Dataset ───────────────────────────────────────
        st.markdown("### 📁 Upload Dataset")
        uploaded_file = st.file_uploader(
            "Drag & drop your CSV file here or click to browse",
            type=["csv"],
            help="Max file size: 200MB · CSV",
            key="csv_uploader",
        )

        # ─── Sample Datasets ─────────────────────────────────────
        st.markdown("### 📦 Sample Datasets")
        st.markdown(
            '<p style="color: #656C7D; font-size: 0.78rem; margin: -6px 0 6px 0;">Or try a sample dataset</p>',
            unsafe_allow_html=True,
        )
        sample_files = _get_sample_files()

        if sample_files:
            sample_choice = st.selectbox(
                "Select a sample dataset",
                options=["— Select —"] + sample_files,
                key="sample_selector",
                label_visibility="collapsed",
            )
        else:
            sample_choice = "— Select —"
            st.info("No sample datasets found in `sample_datasets/`")

        # ─── Process Selection ────────────────────────────────────
        _handle_data_loading(uploaded_file, sample_choice)

        # ─── Dataset Info ─────────────────────────────────────────
        if st.session_state.get("df") is not None:
            df = st.session_state["df"]
            st.divider()
            st.markdown("### 📊 Current Dataset")
            st.markdown(clean_html(f"""
            <div class="sidebar-info-card">
                <div class="dataset-name">
                    📄 {st.session_state.get('source_name', 'Dataset')}
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px;">
                    <div class="sidebar-stat">
                        <div class="stat-value" style="color: #D4A853;">{df.shape[0]:,}</div>
                        <div class="stat-label">Rows</div>
                    </div>
                    <div class="sidebar-stat">
                        <div class="stat-value" style="color: #5B8DEF;">{df.shape[1]}</div>
                        <div class="stat-label">Columns</div>
                    </div>
                </div>
            </div>
            """), unsafe_allow_html=True)

            # Quick actions
            st.divider()
            st.markdown("### ⚡ Quick Actions")
            st.markdown('<div class="ghost-btn">', unsafe_allow_html=True)
            if st.button("🔄 Reset Analysis", use_container_width=True, key="reset_btn"):
                _clear_computed_state()
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # ─── Pro Tip ──────────────────────────────────────────────
        st.divider()
        st.markdown(clean_html("""
        <div class="pro-tip-card">
            <div class="tip-header">
                <span>💡</span>
                <strong>Pro Tip</strong>
            </div>
            <p>Upload a clean dataset for better AI insights and accurate recommendations.</p>
        </div>
        """), unsafe_allow_html=True)

    return st.session_state.get("current_page", "Overview")


def _handle_data_loading(uploaded_file, sample_choice):
    """Handle file upload or sample dataset selection."""
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        file_hash = compute_file_hash(file_bytes)
        source_name = uploaded_file.name

        if st.session_state.get("file_hash") != file_hash:
            try:
                df = load_csv(file_bytes, uploaded_file.name)
                st.session_state["df"] = df
                st.session_state["file_hash"] = file_hash
                st.session_state["source_name"] = source_name
                _clear_computed_state()
                st.success(f"✅ Loaded **{source_name}**")
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")

    elif sample_choice != "— Select —":
        sample_path = os.path.join(SAMPLE_DIR, sample_choice)
        try:
            with open(sample_path, "rb") as f:
                file_bytes = f.read()
            file_hash = compute_file_hash(file_bytes)
            source_name = sample_choice

            if st.session_state.get("file_hash") != file_hash:
                df = load_csv(file_bytes, sample_choice)
                st.session_state["df"] = df
                st.session_state["file_hash"] = file_hash
                st.session_state["source_name"] = source_name
                _clear_computed_state()
                st.success(f"✅ Loaded sample: **{source_name}**")
        except Exception as e:
            st.error(f"❌ Error loading sample: {str(e)}")


def _get_sample_files() -> list:
    """Get list of sample CSV files."""
    if not os.path.exists(SAMPLE_DIR):
        os.makedirs(SAMPLE_DIR, exist_ok=True)
        return []
    return [f for f in os.listdir(SAMPLE_DIR) if f.endswith(".csv")]


def _clear_computed_state():
    """Clear all computed results from session state."""
    keys_to_clear = [
        "overview", "missing_analysis", "column_stats",
        "outlier_summary", "correlation_matrix", "top_correlations",
        "cleaning_suggestions", "charts_generated",
        "ml_results", "feature_importance", "model_recommendations",
        "ai_insights", "train_result", "pdf_report", "cleaned_df",
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]

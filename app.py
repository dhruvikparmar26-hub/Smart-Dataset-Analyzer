"""
Smart Dataset Explorer — Main Streamlit Application

AI-Powered dataset analysis tool with sidebar navigation.
Run: streamlit run app.py
"""

import streamlit as st
import os
from frontend.utils import clean_html
from backend.preprocessing import load_csv, compute_file_hash

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_datasets")

# ─── Page Configuration (MUST be first Streamlit call) ────────────
st.set_page_config(
    page_title="Smart Dataset Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "# Smart Dataset Explorer\nAI-Powered Automated Data Analysis",
    },
)

# ─── Load Custom CSS ──────────────────────────────────────────────
css_path = os.path.join(os.path.dirname(__file__), "frontend", "styles", "custom.css")
if os.path.exists(css_path):
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ─── Google Fonts ─────────────────────────────────────────────────
st.markdown(clean_html("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
"""), unsafe_allow_html=True)

# ─── Initialize Session State ────────────────────────────────────
DEFAULT_STATE = {
    "df": None,
    "file_hash": None,
    "source_name": None,
    "overview": None,
    "missing_analysis": None,
    "column_stats": None,
    "outlier_summary": None,
    "correlation_matrix": None,
    "top_correlations": None,
    "cleaning_suggestions": None,
    "feature_importance": None,
    "model_recommendations": None,
    "ai_insights": None,
    "train_result": None,
    "pdf_report": None,
    "cleaned_df": None,
    "current_page": "Overview",
}

for key, default in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Import Components ───────────────────────────────────────────
from frontend.sidebar import render_sidebar
from frontend.tabs.overview import render_overview_tab
from frontend.tabs.data_quality import render_data_quality_tab
from frontend.tabs.charts import render_charts_tab
from frontend.tabs.ml import render_ml_tab
from frontend.tabs.ai_insights import render_ai_insights_tab

# ─── Render Sidebar (returns selected page) ──────────────────────
page = render_sidebar()

# ─── Get DataFrame ───────────────────────────────────────────────
df = st.session_state.get("df")

# ─── Main Content Area ───────────────────────────────────────────
if df is not None:
    # Route to selected page
    if page == "Overview":
        render_overview_tab(df)
    elif page == "Data Quality":
        render_data_quality_tab(df)
    elif page == "Charts":
        render_charts_tab(df)
    elif page == "ML Recommendations":
        render_ml_tab(df)
    elif page == "AI Insights":
        render_ai_insights_tab(df)

else:
    # ─── Welcome / Hero Section (no data loaded) ─────────────────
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
        if st.button("📁 Upload Dataset", key="welcome_upload_btn", type="primary", use_container_width=True):
            st.toast("👈 Drag & drop a CSV file or choose a sample dataset in the sidebar!", icon="📁")

    with col_b2:
        if st.button("🔍 View Demo", key="welcome_demo_btn", use_container_width=True):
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

    # Quick Start Guide
    st.markdown(clean_html("""
    <div class="section-header fade-in-up">
        <h3>⚡ Quick Start Guide</h3>
    </div>
    """), unsafe_allow_html=True)

    q1, q2, q3, q4, q5 = st.columns(5)
    guides = [
        ("📁", "Upload Dataset", "Upload your CSV file in the sidebar"),
        ("📋", "Explore Overview", "Get a summary of your dataset"),
        ("🔍", "Check Quality", "Review data quality metrics"),
        ("📊", "Visualize Data", "Explore interactive charts"),
        ("🧠", "Get AI Insights", "Receive AI-powered insights"),
    ]

    for col, (icon, title, desc) in zip([q1, q2, q3, q4, q5], guides):
        with col:
            st.markdown(clean_html(f"""
            <div class="qs-card">
                <div class="qs-icon">{icon}</div>
                <h5>{title}</h5>
                <p>{desc}</p>
            </div>
            """), unsafe_allow_html=True)

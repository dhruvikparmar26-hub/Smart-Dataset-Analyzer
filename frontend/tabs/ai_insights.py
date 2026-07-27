"""
ai_insights.py — AI Insights tab: LLM-powered analysis, dataset Q&A, PDF report.
"""

import streamlit as st
import pandas as pd
from frontend.utils import clean_html
from backend.insights import generate_insights, generate_dataset_qa
from backend.report_generator import generate_pdf_report
from backend.preprocessing import get_overview, get_missing_analysis, suggest_cleaning
from backend.outliers import get_outlier_summary
from backend.correlation import get_top_correlations


def render_ai_insights_tab(df: pd.DataFrame):
    """Render the AI Insights tab."""

    st.markdown(clean_html("""
    <div class="section-header fade-in-up">
        <h3>🧠 AI-Powered Insights</h3>
    </div>
    """), unsafe_allow_html=True)

    st.markdown(clean_html("""
    <div class="privacy-banner">
        <p>
            🔒 <strong>Privacy-first:</strong> Only computed summary statistics are sent to the AI —
            never your raw data. Insights are generated using Google Gemini.
        </p>
    </div>
    """), unsafe_allow_html=True)

    if "overview" not in st.session_state or st.session_state["overview"] is None:
        st.session_state["overview"] = get_overview(df)
    if "missing_analysis" not in st.session_state or st.session_state["missing_analysis"] is None:
        st.session_state["missing_analysis"] = get_missing_analysis(df)
    if "outlier_summary" not in st.session_state or st.session_state["outlier_summary"] is None:
        st.session_state["outlier_summary"] = get_outlier_summary(df)
    if "top_correlations" not in st.session_state or st.session_state["top_correlations"] is None:
        st.session_state["top_correlations"] = get_top_correlations(df, n=15)
    if "cleaning_suggestions" not in st.session_state or st.session_state["cleaning_suggestions"] is None:
        st.session_state["cleaning_suggestions"] = suggest_cleaning(df)

    overview = st.session_state["overview"]
    missing_df = st.session_state["missing_analysis"]
    outlier_df = st.session_state["outlier_summary"]
    top_corr = st.session_state["top_correlations"]
    cleaning_suggestions = st.session_state["cleaning_suggestions"]

    # ─── Generate Insights Button ─────────────────────────────────
    col1, col2 = st.columns([2, 1])
    with col1:
        generate_btn = st.button(
            "✨ Generate AI Insights",
            use_container_width=True,
            key="generate_insights_btn",
            type="primary",
        )
    with col2:
        if "ai_insights" in st.session_state:
            if st.button("🔄 Regenerate", use_container_width=True, key="regen_btn"):
                del st.session_state["ai_insights"]
                generate_btn = True

    if generate_btn and "ai_insights" not in st.session_state:
        with st.spinner("🧠 Analyzing your dataset with AI... This may take 15-30 seconds."):
            missing_str = missing_df.to_string(index=False) if not missing_df.empty else "No missing values"
            outlier_str = outlier_df.to_string(index=False) if not outlier_df.empty else "No outliers detected"
            corr_str = top_corr.to_string(index=False) if not top_corr.empty else "No correlations computed"

            fi_str = None
            if "feature_importance" in st.session_state:
                fi = st.session_state["feature_importance"]
                if not fi.empty:
                    fi_str = fi.head(15).to_string(index=False)

            insights = generate_insights(
                overview=overview,
                missing_analysis=missing_str,
                outlier_summary=outlier_str,
                top_correlations=corr_str,
                feature_importances=fi_str,
                cleaning_suggestions=cleaning_suggestions,
            )
            st.session_state["ai_insights"] = insights

    # ─── Display Insights ─────────────────────────────────────────
    if "ai_insights" in st.session_state:
        st.markdown(clean_html("""
        <div class="ai-panel fade-in-up">
            <div class="ai-panel-header"></div>
            <div class="ai-panel-title">
                <span class="label">🧠 AI Analysis</span>
                <span class="badge">Gemini</span>
            </div>
        </div>
        """), unsafe_allow_html=True)

        st.markdown(clean_html('<div class="ai-panel-body">'), unsafe_allow_html=True)
        st.markdown(st.session_state["ai_insights"])
        st.markdown(clean_html('</div>'), unsafe_allow_html=True)
    else:
        st.markdown(clean_html("""
        <div class="empty-state glass-card-static">
            <div class="emoji">🤖</div>
            <h3>Ready to Analyze</h3>
            <p>Click "Generate AI Insights" to get AI-powered analysis of your dataset.</p>
        </div>
        """), unsafe_allow_html=True)

    st.divider()

    # ─── Ask Your Dataset ─────────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>💬 Ask Your Dataset</h3>
    </div>
    """), unsafe_allow_html=True)

    question = st.text_input(
        "Ask a question about your data",
        placeholder="e.g., Which columns have the most impact on the target variable?",
        key="dataset_qa_input",
    )

    if question:
        if st.button("🔍 Get Answer", key="qa_btn"):
            with st.spinner("Thinking..."):
                desc_str = df.describe().to_string()
                answer = generate_dataset_qa(question, overview, desc_str)
                st.session_state["qa_answer"] = answer

    if "qa_answer" in st.session_state:
        st.markdown(clean_html("""
        <div class="glass-card-static" style="border-left: 3px solid #D4A853;">
            <h4 style="color: #D4A853 !important; margin: 0 0 10px 0;">💡 Answer</h4>
        </div>
        """), unsafe_allow_html=True)
        st.markdown(st.session_state["qa_answer"])

    st.divider()

    # ─── PDF Report Download ──────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>📄 Download Report</h3>
    </div>
    """), unsafe_allow_html=True)

    st.markdown("Generate a comprehensive PDF report with all your analysis results.")

    if st.button("📄 Generate PDF Report", use_container_width=True, key="gen_pdf_btn"):
        with st.spinner("Generating PDF report..."):
            try:
                pdf_bytes = generate_pdf_report(
                    overview=overview,
                    missing_df=missing_df,
                    outlier_df=outlier_df,
                    top_correlations=top_corr,
                    cleaning_suggestions=cleaning_suggestions,
                    ai_insights=st.session_state.get("ai_insights"),
                    source_name=st.session_state.get("source_name", "Dataset"),
                )
                st.session_state["pdf_report"] = pdf_bytes
                st.success("✅ PDF report generated!")
            except Exception as e:
                st.error(f"❌ Error generating PDF: {str(e)}")

    if "pdf_report" in st.session_state and st.session_state["pdf_report"] is not None:
        st.download_button(
            "📥 Download PDF Report",
            data=st.session_state["pdf_report"],
            file_name=f"dataset_report_{st.session_state.get('source_name', 'analysis')}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="download_pdf_btn",
        )

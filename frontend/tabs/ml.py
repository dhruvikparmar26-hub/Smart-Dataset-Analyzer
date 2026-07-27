"""
ml.py — ML tab: target selection, problem type inference, model recommendations, feature importance.
"""

import streamlit as st
import pandas as pd
from frontend.utils import clean_html
from backend.model_selector import (
    infer_problem_type, recommend_models,
    compute_feature_importance, train_quick_model,
)
from backend.visualization import build_feature_importance


def render_ml_tab(df: pd.DataFrame):
    """Render the Machine Learning tab."""

    st.markdown(clean_html("""
    <div class="section-header fade-in-up">
        <h3>🤖 Machine Learning Analysis</h3>
    </div>
    """), unsafe_allow_html=True)

    all_cols = df.columns.tolist()

    if len(all_cols) < 2:
        st.warning("Need at least 2 columns for ML analysis.")
        return

    # ─── Target Column Selection ──────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>🎯 Select Target Column</h3>
    </div>
    """), unsafe_allow_html=True)
    st.markdown("Choose the column you want to predict:")

    target_col = st.selectbox(
        "Target column",
        options=all_cols,
        index=len(all_cols) - 1,
        key="target_col_select",
    )

    if not target_col:
        return

    # ─── Problem Type ─────────────────────────────────────────────
    problem_type = infer_problem_type(df, target_col)

    pt_color = "#D4A853" if problem_type == "classification" else "#5B8DEF"
    pt_icon = "🏷️" if problem_type == "classification" else "📈"
    pt_label = problem_type.upper()

    st.markdown(clean_html(f"""
    <div class="problem-badge">
        <span class="badge-icon">{pt_icon}</span>
        <span class="badge-label" style="color: {pt_color};">{pt_label}</span>
        <span class="badge-detail">
            ({df[target_col].nunique()} unique values in target)
        </span>
    </div>
    """), unsafe_allow_html=True)

    st.divider()

    # ─── Model Recommendations ────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>📋 Recommended Models</h3>
    </div>
    """), unsafe_allow_html=True)

    recommendations = recommend_models(
        problem_type, n_rows=len(df),
        n_features=df.shape[1] - 1,
    )

    for rec in recommendations:
        complexity_badge = {
            "Low": "badge-green",
            "Medium": "badge-amber",
            "High": "badge-red",
        }.get(rec["complexity"], "badge-blue")

        speed_badge = {
            "Fast": "badge-green",
            "Medium": "badge-amber",
            "Slow": "badge-red",
        }.get(rec["speed"], "badge-blue")

        st.markdown(clean_html(f"""
        <div class="ml-card">
            <div class="ml-card-header">
                <h4>{rec['icon']} {rec['name']}</h4>
                <div class="ml-card-badges">
                    <span class="badge {complexity_badge}">Complexity: {rec['complexity']}</span>
                    <span class="badge {speed_badge}">Speed: {rec['speed']}</span>
                </div>
            </div>
            <div class="ml-card-body">
                {rec['rationale']}
            </div>
        </div>
        """), unsafe_allow_html=True)

    st.divider()

    # ─── Feature Importance ───────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>📊 Feature Importance</h3>
    </div>
    """), unsafe_allow_html=True)

    if st.button("🔍 Compute Feature Importance", use_container_width=True, key="compute_fi"):
        with st.spinner("Training Random Forest to extract feature importances..."):
            fi = compute_feature_importance(df, target_col)
            st.session_state["feature_importance"] = fi
            st.session_state["fi_target"] = target_col

    if "feature_importance" in st.session_state and st.session_state.get("fi_target") == target_col:
        fi = st.session_state["feature_importance"]
        if not fi.empty and "Error" not in fi["Feature"].values:
            st.markdown(clean_html("""
            <div class="chart-container">
                <div class="chart-title">Feature Importance (Random Forest)</div>
                <div class="chart-desc">Relative importance of each feature for prediction</div>
            </div>
            """), unsafe_allow_html=True)
            fig = build_feature_importance(fi.head(20))
            fig.update_layout(height=max(360, 30 * len(fi.head(20))))
            st.plotly_chart(fig, use_container_width=True, key="fi_chart")

            with st.expander("📋 Full Feature Importance Table", expanded=False):
                st.dataframe(fi, use_container_width=True)
        else:
            st.error("Could not compute feature importance. Check the dataset and target column.")

    st.divider()

    # ─── Quick Model Training ─────────────────────────────────────
    st.markdown(clean_html("""
    <div class="section-header">
        <h3>⚡ Quick Model Training</h3>
    </div>
    """), unsafe_allow_html=True)
    st.markdown("Train a model and see evaluation metrics:")

    model_options = [rec["class_name"] for rec in recommendations]
    model_names = [rec["name"] for rec in recommendations]

    selected_idx = st.selectbox(
        "Choose a model to train",
        options=range(len(model_options)),
        format_func=lambda i: f"{recommendations[i]['icon']} {model_names[i]}",
        key="model_train_select",
    )

    if st.button("🚀 Train Model", use_container_width=True, key="train_model_btn"):
        with st.spinner(f"Training {model_names[selected_idx]}..."):
            result = train_quick_model(df, target_col, model_options[selected_idx])

            if "error" in result:
                st.error(f"❌ {result['error']}")
            else:
                st.session_state["train_result"] = result

    if "train_result" in st.session_state and st.session_state["train_result"] is not None:
        result = st.session_state["train_result"]
        if result is not None and "error" not in result:
            st.success(f"✅ Model trained successfully!")

            metrics = result["metrics"]
            cols = st.columns(len(metrics))
            for i, (metric_name, metric_val) in enumerate(metrics.items()):
                with cols[i]:
                    display_name = metric_name.replace("_", " ").title()
                    st.markdown(clean_html(f"""
                    <div class="metric-card">
                        <div class="metric-label">📊 {display_name}</div>
                        <div class="metric-value gradient">{metric_val:.4f}</div>
                    </div>
                    """), unsafe_allow_html=True)

            st.markdown(clean_html(f"""
            <div class="glass-card-static" style="margin-top: 12px; padding: 14px 20px;">
                <p style="color: var(--text-muted); margin: 0; font-size: 0.85rem;">
                    📊 Train: {result['train_size']:,} samples &nbsp;·&nbsp;
                    Test: {result['test_size']:,} samples &nbsp;·&nbsp;
                    Features: {result['n_features']}
                </p>
            </div>
            """), unsafe_allow_html=True)

"""
insights.py — LLM-powered business insights using Google Gemini (google-genai SDK).

Sends ONLY computed summary statistics to the LLM — never raw data.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def build_insight_prompt(
    overview: dict,
    missing_analysis: str,
    outlier_summary: str,
    top_correlations: str,
    feature_importances: str = None,
    cleaning_suggestions: list = None,
) -> str:
    """
    Construct a concise prompt from pre-computed summary statistics.
    Never includes raw dataset — only aggregated stats.
    """
    prompt = f"""You are an expert data scientist and business analyst. Analyze these dataset statistics and provide actionable business insights.

## Dataset Overview
- Rows: {overview.get('rows', 'N/A'):,}
- Columns: {overview.get('cols', 'N/A')}
- Memory: {overview.get('memory_mb', 'N/A')} MB
- Duplicate Rows: {overview.get('duplicate_count', 'N/A')}
- Overall Missing: {overview.get('missing_pct', 'N/A')}%
- Numeric Columns: {', '.join(overview.get('numeric_cols', [])[:20])}
- Categorical Columns: {', '.join(overview.get('categorical_cols', [])[:20])}

## Missing Values Analysis
{missing_analysis}

## Outlier Summary
{outlier_summary}

## Top Correlations
{top_correlations}
"""

    if feature_importances:
        prompt += f"""
## Feature Importance (Random Forest)
{feature_importances}
"""

    if cleaning_suggestions:
        suggestions_text = "\n".join([f"- {s.get('description', '')}" for s in cleaning_suggestions[:15]])
        prompt += f"""
## Cleaning Suggestions
{suggestions_text}
"""

    prompt += """
## Your Task
Provide a comprehensive analysis with:

1. **Executive Summary** (2-3 sentences - what is the story of this data?)
2. **Key Findings** (5-7 bullet points of the most important patterns)
3. **Data Quality Assessment** (rate quality, highlight issues)
4. **Correlation Insights** (what do the correlations reveal? any surprising relationships?)
5. **Actionable Recommendations** (3-5 specific, business-oriented actions)
6. **Potential Next Steps** (what analyses should be done next?)

Format your response in clean markdown. Be specific and reference actual column names and values from the statistics provided.
"""

    return prompt


def generate_insights(
    overview: dict,
    missing_analysis: str,
    outlier_summary: str,
    top_correlations: str,
    feature_importances: str = None,
    cleaning_suggestions: list = None,
) -> str:
    """
    Generate AI insights using Google Gemini (google-genai SDK).
    
    Tries gemini-2.0-flash with fallback models and quota error handling.
    """
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        return ("⚠️ **Google API Key not configured.**\n\n"
                "Please add your Gemini API key to the `.env` file:\n"
                "```\nGOOGLE_API_KEY=your_key_here\n```")

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        prompt = build_insight_prompt(
            overview, missing_analysis, outlier_summary,
            top_correlations, feature_importances, cleaning_suggestions,
        )

        models_to_try = ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-2.5-flash"]
        last_error = None

        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text
            except Exception as err:
                last_error = str(err)
                if "QUOTA" in last_error.upper() or "RESOURCE_EXHAUSTED" in last_error.upper():
                    # Return informative quota fallback analysis instead of raw crash
                    return _generate_rule_based_insight_fallback(
                        overview, missing_analysis, outlier_summary, top_correlations
                    ) + f"\n\n---\n*Note: Gemini API Quota limit reached ({last_error[:120]}...). Showing rule-based summary above.*"

        return f"❌ **Error generating insights**: {last_error}"

    except ImportError:
        return ("❌ **google-genai package not installed.**\n\n"
                "Run: `pip install google-genai`")

    except Exception as e:
        return f"❌ **Error generating insights**: {str(e)}"


def _generate_rule_based_insight_fallback(overview: dict, missing_analysis: str, outlier_summary: str, top_correlations: str) -> str:
    """Generate a high-quality local analysis when LLM API quota is exhausted."""
    rows = overview.get('rows', 0)
    cols = overview.get('cols', 0)
    missing_pct = overview.get('missing_pct', 0)
    duplicates = overview.get('duplicate_count', 0)
    num_cols = len(overview.get('numeric_cols', []))
    cat_cols = len(overview.get('categorical_cols', []))

    quality_grade = "A (Excellent)" if missing_pct < 1 and duplicates == 0 else "B (Good)" if missing_pct < 5 else "C (Needs Cleaning)"

    return f"""### 📊 Automated Rule-Based Business Summary

#### 1. Executive Summary
This dataset contains **{rows:,} records** across **{cols} features** ({num_cols} numeric, {cat_cols} categorical). Overall data completeness is **{100 - missing_pct:.1f}%**, with {duplicates} duplicate rows.

#### 2. Key Data Quality Findings
- **Data Quality Rating**: **{quality_grade}**
- **Missing Value Impact**: {missing_pct:.1f}% total cell missingness across the dataset.
- **Duplicate Rows**: {duplicates} duplicate records identified.

#### 3. Top Analytical Takeaways
- Dataset spans {num_cols} quantitative indicators suitable for regression and correlation modelling.
- {cat_cols} categorical features provide clear segmentation dimensions for cohort analysis.

#### 4. Recommended Next Actions
- Apply missing value imputation (median for numeric, mode for categorical).
- Perform feature scaling before training linear machine learning algorithms.
- Export cleaned dataset from the **Data Quality** tab for downstream analysis.
"""


def generate_dataset_qa(question: str, overview: dict, sample_stats: str) -> str:
    """
    Answer a natural language question about the dataset using Gemini.
    """
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        return "⚠️ API key not configured. Add GOOGLE_API_KEY to .env file."

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        prompt = f"""You are a data analyst assistant. Answer this question about a dataset based on the statistics provided.

## Dataset Statistics
- Rows: {overview.get('rows', 'N/A'):,}, Columns: {overview.get('cols', 'N/A')}
- Numeric: {', '.join(overview.get('numeric_cols', [])[:15])}
- Categorical: {', '.join(overview.get('categorical_cols', [])[:15])}

## Summary Statistics
{sample_stats}

## Question
{question}

Provide a clear, concise answer based on the available statistics. If the question cannot be answered from these statistics alone, explain what additional data would be needed.
"""

        models_to_try = ["gemini-2.0-flash", "gemini-1.5-flash"]
        for m in models_to_try:
            try:
                response = client.models.generate_content(model=m, contents=prompt)
                return response.text
            except Exception as e:
                if "QUOTA" in str(e).upper():
                    return f"💡 **Answer (Local Summary)**: Based on the dataset summary of {overview.get('rows', 0):,} rows and {overview.get('cols', 0)} columns: {question} can be analyzed by plotting the relevant features under the **Charts** tab or training a predictive model under the **ML** tab."

        return "❌ Could not reach Gemini API. Please check rate limits."

    except Exception as e:
        return f"❌ Error: {str(e)}"

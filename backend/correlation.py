"""
correlation.py — Correlation analysis utilities.

All functions are pure: DataFrame in, results out.
No Streamlit imports.
"""

import pandas as pd
import numpy as np


def compute_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """
    Compute correlation matrix for numeric columns.
    
    Args:
        df: Input DataFrame
        method: 'pearson', 'spearman', or 'kendall'
    
    Returns:
        Correlation matrix as DataFrame
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return pd.DataFrame()
    
    return numeric_df.corr(method=method).round(4)


def get_top_correlations(df: pd.DataFrame, n: int = 10, method: str = "pearson") -> pd.DataFrame:
    """
    Get top N positively and negatively correlated column pairs.
    
    Returns DataFrame with columns: Feature 1, Feature 2, Correlation, Strength
    """
    corr_matrix = compute_correlation_matrix(df, method)
    
    if corr_matrix.empty:
        return pd.DataFrame(columns=["Feature 1", "Feature 2", "Correlation", "Strength"])
    
    # Get upper triangle pairs (exclude diagonal)
    pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append({
                "Feature 1": cols[i],
                "Feature 2": cols[j],
                "Correlation": corr_matrix.iloc[i, j],
            })
    
    if not pairs:
        return pd.DataFrame(columns=["Feature 1", "Feature 2", "Correlation", "Strength"])
    
    result = pd.DataFrame(pairs)
    result["Abs_Correlation"] = result["Correlation"].abs()
    result = result.sort_values("Abs_Correlation", ascending=False).head(n)
    
    # Add strength labels
    def _strength(val):
        abs_val = abs(val)
        if abs_val >= 0.8:
            return "🔴 Very Strong"
        elif abs_val >= 0.6:
            return "🟠 Strong"
        elif abs_val >= 0.4:
            return "🟡 Moderate"
        elif abs_val >= 0.2:
            return "🟢 Weak"
        else:
            return "⚪ Very Weak"
    
    result["Strength"] = result["Correlation"].apply(_strength)
    result["Correlation"] = result["Correlation"].round(4)
    result = result.drop(columns=["Abs_Correlation"]).reset_index(drop=True)
    
    return result


def get_correlation_insights(df: pd.DataFrame, threshold: float = 0.7) -> dict:
    """
    Get correlation insights: highly correlated pairs, multicollinearity warnings, etc.
    
    Returns dict with:
    - high_positive: pairs with corr > threshold
    - high_negative: pairs with corr < -threshold
    - multicollinear_groups: groups of features that are highly correlated
    """
    corr_matrix = compute_correlation_matrix(df)
    
    if corr_matrix.empty:
        return {"high_positive": [], "high_negative": [], "multicollinear_groups": []}
    
    high_positive = []
    high_negative = []
    cols = corr_matrix.columns
    
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if val >= threshold:
                high_positive.append((cols[i], cols[j], round(val, 4)))
            elif val <= -threshold:
                high_negative.append((cols[i], cols[j], round(val, 4)))
    
    # Simple multicollinearity grouping
    multicollinear_groups = []
    seen = set()
    for f1, f2, _ in high_positive:
        if f1 not in seen and f2 not in seen:
            group = {f1, f2}
            # Find other features correlated with both
            for f3, f4, _ in high_positive:
                if f3 in group or f4 in group:
                    group.add(f3)
                    group.add(f4)
            multicollinear_groups.append(sorted(group))
            seen.update(group)
    
    return {
        "high_positive": high_positive,
        "high_negative": high_negative,
        "multicollinear_groups": multicollinear_groups,
    }

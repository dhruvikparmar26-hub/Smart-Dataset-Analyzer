"""
outliers.py — IQR and Z-score based outlier detection.

All functions are pure: take a DataFrame in, return results out.
No Streamlit imports.
"""

import pandas as pd
import numpy as np
from scipy import stats


def detect_iqr(df: pd.DataFrame, col: str, multiplier: float = 1.5) -> dict:
    """
    Detect outliers in a numeric column using the IQR method.
    
    Returns dict with:
    - q1, q3, iqr, lower_bound, upper_bound
    - outlier_count, outlier_pct
    - outlier_indices (list of row indices)
    """
    series = df[col].dropna()
    
    if len(series) == 0:
        return {
            "column": col,
            "method": "IQR",
            "q1": None, "q3": None, "iqr": None,
            "lower_bound": None, "upper_bound": None,
            "outlier_count": 0, "outlier_pct": 0.0,
            "outlier_indices": [],
        }

    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
    outlier_indices = df.index[outlier_mask & df[col].notna()].tolist()
    outlier_count = len(outlier_indices)
    outlier_pct = round((outlier_count / len(series)) * 100, 2)

    return {
        "column": col,
        "method": "IQR",
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "outlier_indices": outlier_indices,
    }


def detect_zscore(df: pd.DataFrame, col: str, threshold: float = 3.0) -> dict:
    """
    Detect outliers in a numeric column using Z-score method.
    
    Returns dict with:
    - threshold, mean, std
    - outlier_count, outlier_pct
    - outlier_indices
    """
    series = df[col].dropna()
    
    if len(series) < 2:
        return {
            "column": col,
            "method": "Z-Score",
            "threshold": threshold,
            "mean": None, "std": None,
            "outlier_count": 0, "outlier_pct": 0.0,
            "outlier_indices": [],
        }

    mean = float(series.mean())
    std = float(series.std())

    if std == 0:
        return {
            "column": col,
            "method": "Z-Score",
            "threshold": threshold,
            "mean": round(mean, 4), "std": 0.0,
            "outlier_count": 0, "outlier_pct": 0.0,
            "outlier_indices": [],
        }

    z_scores = np.abs(stats.zscore(df[col].fillna(df[col].median())))
    outlier_mask = z_scores > threshold
    outlier_indices = df.index[outlier_mask].tolist()
    outlier_count = len(outlier_indices)
    outlier_pct = round((outlier_count / len(series)) * 100, 2)

    return {
        "column": col,
        "method": "Z-Score",
        "threshold": threshold,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "outlier_indices": outlier_indices,
    }


def get_outlier_summary(df: pd.DataFrame, iqr_multiplier: float = 1.5, zscore_threshold: float = 3.0) -> pd.DataFrame:
    """
    Get outlier summary for all numeric columns using both IQR and Z-score.
    
    Returns DataFrame with columns:
    Column, IQR_Outliers, IQR_Pct, ZScore_Outliers, ZScore_Pct,
    Lower_Bound, Upper_Bound, Severity
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    records = []

    for col in numeric_cols:
        iqr_result = detect_iqr(df, col, iqr_multiplier)
        zscore_result = detect_zscore(df, col, zscore_threshold)

        # Severity based on IQR outlier percentage
        iqr_pct = iqr_result["outlier_pct"]
        if iqr_pct > 10:
            severity = "🔴 High"
        elif iqr_pct > 5:
            severity = "🟡 Medium"
        elif iqr_pct > 0:
            severity = "🟢 Low"
        else:
            severity = "✅ None"

        records.append({
            "Column": col,
            "IQR Outliers": iqr_result["outlier_count"],
            "IQR %": iqr_result["outlier_pct"],
            "Z-Score Outliers": zscore_result["outlier_count"],
            "Z-Score %": zscore_result["outlier_pct"],
            "Lower Bound": iqr_result["lower_bound"],
            "Upper Bound": iqr_result["upper_bound"],
            "Severity": severity,
        })

    result = pd.DataFrame(records)
    if not result.empty:
        result = result.sort_values("IQR %", ascending=False).reset_index(drop=True)
    return result

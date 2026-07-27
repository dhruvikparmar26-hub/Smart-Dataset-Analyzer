"""
preprocessing.py — CSV parsing, dataset overview, cleaning suggestions.

All functions are pure: take a DataFrame (and simple params) in,
return a result (DataFrame, dict) out. No Streamlit imports.
"""

import pandas as pd
import numpy as np
import io
import csv
import hashlib


# Common null-like strings treated as missing
NULL_STRINGS = [
    "", "N/A", "n/a", "NA", "na", "N/a",
    "-", "--", "---",
    "null", "NULL", "Null",
    "none", "None", "NONE",
    "nan", "NaN", "NAN",
    "missing", "MISSING", "Missing",
    ".", "?", "undefined",
]


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute MD5 hash of file content for change detection."""
    return hashlib.md5(file_bytes).hexdigest()


def load_csv(file_bytes: bytes, filename: str = "upload.csv") -> pd.DataFrame:
    """
    Load a CSV with robust handling for messy real-world files.
    
    - Encoding fallback: utf-8 → latin-1 → cp1252
    - Delimiter sniffing via csv.Sniffer
    - Common null-like strings treated as NaN
    """
    encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]
    content = None

    for enc in encodings:
        try:
            content = file_bytes.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue

    if content is None:
        raise ValueError("Could not decode the CSV file with any supported encoding.")

    # Sniff delimiter
    try:
        sample = content[:8192]
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    # Parse with pandas
    df = pd.read_csv(
        io.StringIO(content),
        delimiter=delimiter,
        na_values=NULL_STRINGS,
        keep_default_na=True,
        on_bad_lines="skip",
        engine="python",
    )

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Strip whitespace from string columns
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # Try to infer better dtypes
    df = _infer_dtypes(df)

    return df


def _infer_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Try to convert object columns to numeric or datetime where possible."""
    for col in df.select_dtypes(include=["object"]).columns:
        # Try numeric first
        try:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() / len(df) > 0.7:  # >70% convertible
                df[col] = converted
                continue
        except (ValueError, TypeError):
            pass

        # Try datetime
        try:
            converted = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)
            if converted.notna().sum() / len(df) > 0.7:
                df[col] = converted
                continue
        except (ValueError, TypeError):
            pass

    return df


def get_overview(df: pd.DataFrame) -> dict:
    """
    Return a comprehensive dataset overview.
    
    Returns dict with: rows, cols, memory_mb, dtypes, duplicate_count,
    missing_total, missing_pct, numeric_cols, categorical_cols, datetime_cols
    """
    memory_bytes = df.memory_usage(deep=True).sum()
    memory_mb = round(memory_bytes / (1024 * 1024), 2)

    dtype_counts = df.dtypes.value_counts().to_dict()
    dtype_counts = {str(k): int(v) for k, v in dtype_counts.items()}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()

    total_cells = df.shape[0] * df.shape[1]
    missing_total = int(df.isnull().sum().sum())
    missing_pct = round((missing_total / total_cells) * 100, 2) if total_cells > 0 else 0

    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "memory_mb": memory_mb,
        "memory_bytes": int(memory_bytes),
        "dtypes": dtype_counts,
        "duplicate_count": int(df.duplicated().sum()),
        "missing_total": missing_total,
        "missing_pct": missing_pct,
        "total_cells": total_cells,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "bool_cols": bool_cols,
    }


def get_missing_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-column missing value analysis with recommendations.
    
    Returns DataFrame with columns:
    Column, Missing_Count, Missing_Pct, Dtype, Recommendation
    """
    records = []
    for col in df.columns:
        missing_count = int(df[col].isnull().sum())
        missing_pct = round((missing_count / len(df)) * 100, 2) if len(df) > 0 else 0
        dtype = str(df[col].dtype)

        # Rule-based recommendation
        if missing_pct == 0:
            recommendation = "✅ No action needed"
        elif missing_pct > 60:
            recommendation = "🗑️ Consider dropping column (>60% missing)"
        elif missing_pct > 30:
            recommendation = "⚠️ High missingness — evaluate if column is useful"
        elif pd.api.types.is_numeric_dtype(df[col]):
            recommendation = "📊 Fill with median (numeric column)"
        elif pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == "object":
            recommendation = "📝 Fill with mode (categorical column)"
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            recommendation = "📅 Forward-fill or interpolate (datetime column)"
        else:
            recommendation = "🔍 Review manually"

        records.append({
            "Column": col,
            "Missing Count": missing_count,
            "Missing %": missing_pct,
            "Dtype": dtype,
            "Recommendation": recommendation,
        })

    result = pd.DataFrame(records)
    # Sort by missing % descending
    result = result.sort_values("Missing %", ascending=False).reset_index(drop=True)
    return result


def get_column_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-column statistics: dtype, unique count, missing, top values, min/max for numerics.
    """
    records = []
    for col in df.columns:
        stats = {
            "Column": col,
            "Dtype": str(df[col].dtype),
            "Unique": int(df[col].nunique()),
            "Missing": int(df[col].isnull().sum()),
            "Missing %": round((df[col].isnull().sum() / len(df)) * 100, 1) if len(df) > 0 else 0,
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            stats["Min"] = round(float(df[col].min()), 4) if df[col].notna().any() else None
            stats["Max"] = round(float(df[col].max()), 4) if df[col].notna().any() else None
            stats["Mean"] = round(float(df[col].mean()), 4) if df[col].notna().any() else None
            stats["Std"] = round(float(df[col].std()), 4) if df[col].notna().any() else None
            stats["Sample Values"] = str(df[col].dropna().head(3).tolist())
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            stats["Min"] = str(df[col].min()) if df[col].notna().any() else None
            stats["Max"] = str(df[col].max()) if df[col].notna().any() else None
            stats["Mean"] = None
            stats["Std"] = None
            stats["Sample Values"] = str(df[col].dropna().head(3).tolist())
        else:
            top_val = df[col].mode()
            stats["Min"] = None
            stats["Max"] = None
            stats["Mean"] = None
            stats["Std"] = None
            stats["Sample Values"] = str(df[col].dropna().head(3).tolist())

        records.append(stats)

    return pd.DataFrame(records)


def suggest_cleaning(df: pd.DataFrame) -> list:
    """
    Generate rule-based cleaning suggestions for the dataset.
    Returns a list of dicts: {type, column, severity, description, action}
    """
    suggestions = []

    # Duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        suggestions.append({
            "type": "duplicates",
            "column": "All",
            "severity": "medium" if dup_count < len(df) * 0.05 else "high",
            "description": f"Found {dup_count} duplicate rows ({round(dup_count/len(df)*100, 1)}%)",
            "action": "drop_duplicates",
        })

    for col in df.columns:
        # High missing columns
        missing_pct = df[col].isnull().sum() / len(df) * 100 if len(df) > 0 else 0
        if missing_pct > 60:
            suggestions.append({
                "type": "missing_high",
                "column": col,
                "severity": "high",
                "description": f"Column '{col}' has {round(missing_pct, 1)}% missing values",
                "action": "drop_column",
            })
        elif 0 < missing_pct <= 60:
            if pd.api.types.is_numeric_dtype(df[col]):
                suggestions.append({
                    "type": "missing_fill",
                    "column": col,
                    "severity": "low",
                    "description": f"Fill {round(missing_pct, 1)}% missing in '{col}' with median",
                    "action": "fill_median",
                })
            elif df[col].dtype == "object":
                suggestions.append({
                    "type": "missing_fill",
                    "column": col,
                    "severity": "low",
                    "description": f"Fill {round(missing_pct, 1)}% missing in '{col}' with mode",
                    "action": "fill_mode",
                })

        # Potential date columns stored as strings
        if df[col].dtype == "object":
            sample = df[col].dropna().head(20)
            try:
                parsed = pd.to_datetime(sample, errors="coerce", infer_datetime_format=True)
                if parsed.notna().sum() / len(sample) > 0.8:
                    suggestions.append({
                        "type": "type_conversion",
                        "column": col,
                        "severity": "low",
                        "description": f"Column '{col}' looks like a date — consider parsing",
                        "action": "parse_date",
                    })
            except Exception:
                pass

            # High cardinality categorical
            if df[col].nunique() > 50 and df[col].nunique() / len(df) > 0.5:
                suggestions.append({
                    "type": "high_cardinality",
                    "column": col,
                    "severity": "medium",
                    "description": f"Column '{col}' has {df[col].nunique()} unique values — may need encoding or binning",
                    "action": "review",
                })

        # Numeric columns that might need scaling
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].notna().any():
            col_range = df[col].max() - df[col].min()
            if col_range > 1000:
                suggestions.append({
                    "type": "scaling",
                    "column": col,
                    "severity": "low",
                    "description": f"Column '{col}' has wide range ({round(col_range, 1)}) — consider normalizing/scaling",
                    "action": "scale",
                })

    return suggestions


def apply_cleaning(df: pd.DataFrame, actions: list) -> pd.DataFrame:
    """
    Apply cleaning actions to DataFrame. Returns a new cleaned DataFrame.
    
    actions: list of dicts with {action, column} keys
    """
    df = df.copy()

    for act in actions:
        action = act.get("action")
        col = act.get("column")

        if action == "drop_duplicates":
            df = df.drop_duplicates()
        elif action == "drop_column" and col in df.columns:
            df = df.drop(columns=[col])
        elif action == "fill_median" and col in df.columns:
            df[col] = df[col].fillna(df[col].median())
        elif action == "fill_mode" and col in df.columns:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
        elif action == "parse_date" and col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)

    return df

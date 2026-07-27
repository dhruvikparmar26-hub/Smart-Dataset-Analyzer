"""
model_selector.py — ML model recommendations, feature importance, quick training.

All functions are pure: DataFrame in, results out.
No Streamlit imports.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, r2_score, mean_absolute_error,
    mean_squared_error, classification_report,
)
import warnings
warnings.filterwarnings("ignore")


def infer_problem_type(df: pd.DataFrame, target_col: str) -> str:
    """
    Infer whether the task is 'classification' or 'regression'
    based on the target column's dtype and cardinality.
    
    Rules:
    - Object/category/bool dtype → classification
    - Numeric with ≤20 unique values → classification
    - Numeric with >20 unique values → regression
    """
    series = df[target_col].dropna()

    if series.dtype == "object" or series.dtype.name == "category" or series.dtype == "bool":
        return "classification"

    if pd.api.types.is_numeric_dtype(series):
        unique_count = series.nunique()
        unique_ratio = unique_count / len(series) if len(series) > 0 else 1

        if unique_count <= 20 or (unique_count <= 50 and unique_ratio < 0.05):
            return "classification"
        else:
            return "regression"

    return "classification"


def recommend_models(problem_type: str, n_rows: int, n_features: int) -> list:
    """
    Recommend ML models based on problem type and dataset characteristics.
    
    Returns list of dicts: {name, class_name, rationale, complexity, speed}
    """
    recommendations = []

    if problem_type == "classification":
        recommendations.append({
            "name": "Logistic Regression",
            "class_name": "LogisticRegression",
            "rationale": "Simple, interpretable baseline. Works well for linearly separable data. "
                        "Great starting point for binary and multi-class classification.",
            "complexity": "Low",
            "speed": "Fast",
            "icon": "📈",
        })
        recommendations.append({
            "name": "Decision Tree Classifier",
            "class_name": "DecisionTreeClassifier",
            "rationale": "Highly interpretable — produces human-readable rules. "
                        "Captures non-linear relationships. No feature scaling needed.",
            "complexity": "Medium",
            "speed": "Fast",
            "icon": "🌳",
        })
        recommendations.append({
            "name": "Random Forest Classifier",
            "class_name": "RandomForestClassifier",
            "rationale": "Ensemble of decision trees — reduces overfitting, handles noise well. "
                        f"Good for datasets with {n_features} features. Most robust choice.",
            "complexity": "High",
            "speed": "Medium" if n_rows < 50000 else "Slow",
            "icon": "🌲",
        })

    else:  # regression
        recommendations.append({
            "name": "Linear Regression",
            "class_name": "LinearRegression",
            "rationale": "Simple, interpretable baseline for continuous targets. "
                        "Assumes linear relationship between features and target.",
            "complexity": "Low",
            "speed": "Fast",
            "icon": "📉",
        })
        recommendations.append({
            "name": "Decision Tree Regressor",
            "class_name": "DecisionTreeRegressor",
            "rationale": "Captures non-linear patterns without feature scaling. "
                        "Easy to interpret but can overfit on noisy data.",
            "complexity": "Medium",
            "speed": "Fast",
            "icon": "🌳",
        })
        recommendations.append({
            "name": "Random Forest Regressor",
            "class_name": "RandomForestRegressor",
            "rationale": "Ensemble method that averages multiple trees — robust to outliers and noise. "
                        f"Handles {n_features} features well. Best default choice.",
            "complexity": "High",
            "speed": "Medium" if n_rows < 50000 else "Slow",
            "icon": "🌲",
        })

    # Add dataset-specific notes
    if n_rows < 100:
        for rec in recommendations:
            rec["rationale"] += " ⚠️ Small dataset — results may not generalize well."
    if n_features > 50:
        for rec in recommendations:
            rec["rationale"] += " Consider feature selection to reduce dimensionality."

    return recommendations


def _prepare_data(df: pd.DataFrame, target_col: str):
    """
    Prepare data for ML: encode categoricals, drop NaN, scale numerics.
    Returns X, y, feature_names.
    """
    work_df = df.copy()

    # Drop rows where target is missing
    work_df = work_df.dropna(subset=[target_col])

    # Separate target
    y = work_df[target_col]
    X = work_df.drop(columns=[target_col])

    # Drop columns with >50% missing
    missing_pct = X.isnull().sum() / len(X)
    cols_to_drop = missing_pct[missing_pct > 0.5].index.tolist()
    X = X.drop(columns=cols_to_drop)

    # Drop datetime columns (not directly usable)
    datetime_cols = X.select_dtypes(include=["datetime64"]).columns.tolist()
    X = X.drop(columns=datetime_cols)

    # Encode categorical features
    label_encoders = {}
    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    # Encode target if categorical
    if y.dtype == "object" or y.dtype.name == "category":
        le_target = LabelEncoder()
        y = pd.Series(le_target.fit_transform(y.astype(str)), name=target_col)

    # Fill remaining NaN with median (numeric) or mode
    for col in X.columns:
        if X[col].isnull().any():
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].fillna(X[col].median())
            else:
                mode = X[col].mode()
                X[col] = X[col].fillna(mode.iloc[0] if not mode.empty else 0)

    feature_names = X.columns.tolist()
    return X, y, feature_names


def compute_feature_importance(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Compute feature importance using a quick Random Forest fit.
    
    Returns DataFrame with 'Feature' and 'Importance' columns, sorted descending.
    """
    try:
        X, y, feature_names = _prepare_data(df, target_col)

        if X.shape[0] < 10 or X.shape[1] < 1:
            return pd.DataFrame(columns=["Feature", "Importance"])

        problem_type = infer_problem_type(df, target_col)

        if problem_type == "classification":
            model = RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
            )
        else:
            model = RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
            )

        # Use a sample for large datasets
        if len(X) > 10000:
            sample_idx = np.random.RandomState(42).choice(len(X), 10000, replace=False)
            X_sample = X.iloc[sample_idx]
            y_sample = y.iloc[sample_idx]
        else:
            X_sample = X
            y_sample = y

        model.fit(X_sample, y_sample)

        importances = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_,
        })
        importances = importances.sort_values("Importance", ascending=False).reset_index(drop=True)

        return importances

    except Exception as e:
        return pd.DataFrame({"Feature": ["Error"], "Importance": [0.0],
                            "Note": [str(e)]})


def train_quick_model(df: pd.DataFrame, target_col: str, model_name: str) -> dict:
    """
    Train a quick model and return evaluation metrics.
    
    Returns dict with: model_name, problem_type, metrics, train_size, test_size
    """
    try:
        X, y, feature_names = _prepare_data(df, target_col)
        problem_type = infer_problem_type(df, target_col)

        if X.shape[0] < 20:
            return {"error": "Dataset too small for train/test split (need ≥20 rows)"}

        # Train/test split
        test_size = 0.2 if len(X) > 100 else 0.3
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        # Select model
        model_map = {
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
            "DecisionTreeClassifier": DecisionTreeClassifier(max_depth=10, random_state=42),
            "RandomForestClassifier": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            "LinearRegression": LinearRegression(),
            "DecisionTreeRegressor": DecisionTreeRegressor(max_depth=10, random_state=42),
            "RandomForestRegressor": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        }

        model = model_map.get(model_name)
        if model is None:
            return {"error": f"Unknown model: {model_name}"}

        # Scale features for linear models
        if model_name in ("LogisticRegression", "LinearRegression"):
            scaler = StandardScaler()
            X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
            X_test = pd.DataFrame(scaler.transform(X_test), columns=feature_names)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Compute metrics
        metrics = {}
        if problem_type == "classification":
            metrics["accuracy"] = round(accuracy_score(y_test, y_pred), 4)
            metrics["f1_score"] = round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4)
        else:
            metrics["r2_score"] = round(r2_score(y_test, y_pred), 4)
            metrics["mae"] = round(mean_absolute_error(y_test, y_pred), 4)
            metrics["rmse"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)

        return {
            "model_name": model_name,
            "problem_type": problem_type,
            "metrics": metrics,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "n_features": len(feature_names),
        }

    except Exception as e:
        return {"error": str(e)}

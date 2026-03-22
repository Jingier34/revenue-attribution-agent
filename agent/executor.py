"""
agent/executor.py
Model executor: trains Linear Regression + XGBoost, computes SHAP, runs backtests.
"""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor


def rolling_splits(df: pd.DataFrame, n_splits: int = 5):
    """Generate rolling time-based train/test index pairs."""
    n = len(df)
    fold_size = n // (n_splits + 1)
    for i in range(1, n_splits + 1):
        train_end = fold_size * i
        test_end = train_end + fold_size
        yield df.index[:train_end], df.index[train_end:test_end]


def bootstrap_shap(X: pd.DataFrame, y: pd.Series, n_iter: int = 200) -> pd.DataFrame:
    """Bootstrap SHAP values to estimate attribution stability."""
    shap_runs = []
    for _ in range(n_iter):
        idx = np.random.choice(len(X), len(X), replace=True)
        X_b, y_b = X.iloc[idx], y.iloc[idx]
        model = XGBRegressor(n_estimators=100, random_state=42)
        model.fit(X_b, y_b)
        explainer = shap.TreeExplainer(model)
        shap_runs.append(np.abs(explainer.shap_values(X)).mean(axis=0))
    arr = np.array(shap_runs)
    return pd.DataFrame({
        "feature": X.columns,
        "mean_shap": arr.mean(axis=0),
        "shap_ci_lower": np.percentile(arr, 2.5, axis=0),
        "shap_ci_upper": np.percentile(arr, 97.5, axis=0),
    }).sort_values("mean_shap", ascending=False)


def execute(df: pd.DataFrame, task: dict) -> dict:
    """
    Run attribution analysis for a given task plan.

    Args:
        df: DataFrame with target metric and feature columns
        task: output from planner.plan()

    Returns:
        dict with model results, SHAP attribution, and backtest metrics
    """
    target = task["target_metric"]
    features = task["features"]

    X = df[features].dropna()
    y = df.loc[X.index, target]

    # ── Linear Regression (interpretable baseline) ──
    lr = LinearRegression()
    lr_maes = []
    for train_idx, test_idx in rolling_splits(pd.DataFrame(index=X.index)):
        lr.fit(X.loc[train_idx], y.loc[train_idx])
        preds = lr.predict(X.loc[test_idx])
        lr_maes.append(mean_absolute_error(y.loc[test_idx], preds))

    # ── XGBoost + SHAP ──
    xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
    xgb_maes = []
    for train_idx, test_idx in rolling_splits(pd.DataFrame(index=X.index)):
        xgb.fit(X.loc[train_idx], y.loc[train_idx])
        preds = xgb.predict(X.loc[test_idx])
        xgb_maes.append(mean_absolute_error(y.loc[test_idx], preds))

    xgb.fit(X, y)  # final fit on full data for SHAP
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X)

    shap_global = pd.DataFrame({
        "feature": features,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)

    bootstrap_results = bootstrap_shap(X, y)

    return {
        "linear_regression": {"rolling_mae": np.mean(lr_maes), "coefficients": dict(zip(features, lr.coef_))},
        "xgboost": {"rolling_mae": np.mean(xgb_maes), "r2": xgb.score(X, y)},
        "shap_global": shap_global,
        "bootstrap_shap": bootstrap_results,
        "shap_monthly": pd.DataFrame(shap_values, index=X.index, columns=features),
    }

"""
utils/preprocessing.py
Feature engineering and data cleaning utilities.
"""

import pandas as pd
import numpy as np


def add_lag_features(df: pd.DataFrame, cols: list, lags: list = [1, 3]) -> pd.DataFrame:
    """Add lag features for time series modeling."""
    for col in cols:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, cols: list, windows: list = [3, 6]) -> pd.DataFrame:
    """Add rolling mean features."""
    for col in cols:
        for w in windows:
            df[f"{col}_roll{w}"] = df[col].rolling(w).mean()
    return df


def remove_outliers(df: pd.DataFrame, col: str, z_thresh: float = 3.0) -> pd.DataFrame:
    """Remove rows where a column exceeds z_thresh standard deviations."""
    z = (df[col] - df[col].mean()) / df[col].std()
    return df[np.abs(z) < z_thresh]


def normalize(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Min-max normalize specified columns."""
    for col in cols:
        mn, mx = df[col].min(), df[col].max()
        df[col] = (df[col] - mn) / (mx - mn + 1e-9)
    return df


def prepare_features(df: pd.DataFrame, features: list, target: str) -> tuple:
    """Full preprocessing pipeline: lag + rolling features, drop NaNs."""
    df = add_lag_features(df, features)
    df = add_rolling_features(df, features)
    df = df.dropna()
    all_features = [c for c in df.columns if c != target]
    return df[all_features], df[target]
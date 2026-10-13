"""
Reusable preprocessing pipeline for the fraud-detection model.

The exact same fitted ColumnTransformer object produced here is used at
both training time and inference time (saved and reloaded via joblib), so
feature engineering can never drift between the two — there is no second,
hand-rolled preprocessing path anywhere else in the codebase.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _make_onehot() -> OneHotEncoder:
    # sparse_output was renamed from `sparse` in scikit-learn 1.2; support
    # either so this doesn't break on older/newer installs.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Build (but do not fit) the training/inference preprocessing pipeline."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_onehot()),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select and order the raw columns the pipeline expects, in one place,
    so training and inference can never disagree on the feature set."""
    missing = [c for c in ALL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[ALL_FEATURES].copy()

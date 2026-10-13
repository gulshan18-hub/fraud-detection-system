"""
Tests for ml/src/preprocessing.py.

Run (from repo root):
    pytest tests/test_preprocessing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from src.config import ALL_FEATURES  # noqa: E402
from src.preprocessing import build_preprocessing_pipeline, select_features  # noqa: E402


def test_select_features_picks_exactly_the_configured_columns(synthetic_df):
    result = select_features(synthetic_df)
    assert list(result.columns) == ALL_FEATURES


def test_select_features_raises_on_missing_column(synthetic_df):
    broken = synthetic_df.drop(columns=["amount"])
    with pytest.raises(ValueError):
        select_features(broken)


def test_pipeline_fit_transform_produces_numeric_dense_array(synthetic_df):
    X = select_features(synthetic_df)
    pipeline = build_preprocessing_pipeline()
    transformed = pipeline.fit_transform(X)
    assert transformed.shape[0] == len(X)
    import numpy as np

    assert np.isfinite(transformed).all()


def test_pipeline_transform_after_fit_matches_column_count(synthetic_df):
    X = select_features(synthetic_df)
    pipeline = build_preprocessing_pipeline()
    train_transformed = pipeline.fit_transform(X.iloc[:1000])
    test_transformed = pipeline.transform(X.iloc[1000:])
    assert train_transformed.shape[1] == test_transformed.shape[1]


def test_pipeline_handles_unseen_category_without_error(synthetic_df):
    X = select_features(synthetic_df)
    pipeline = build_preprocessing_pipeline()
    pipeline.fit(X)

    novel = X.iloc[[0]].copy()
    novel["location"] = "Nowhere City"
    transformed = pipeline.transform(novel)
    assert transformed.shape[0] == 1

"""
Tests for ml/src/smote_fallback.py.

Run (from repo root):
    pytest tests/test_smote_fallback.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from src.smote_fallback import SimpleSMOTE  # noqa: E402


@pytest.fixture
def imbalanced_data():
    rng = np.random.default_rng(0)
    X_majority = rng.normal(0, 1, size=(180, 4))
    X_minority = rng.normal(5, 1, size=(20, 4))
    X = np.vstack([X_majority, X_minority])
    y = np.array([0] * 180 + [1] * 20)
    return X, y


def test_balances_the_classes(imbalanced_data):
    X, y = imbalanced_data
    X_res, y_res = SimpleSMOTE(k_neighbors=5, random_state=0).fit_resample(X, y)
    counts = np.bincount(y_res)
    assert counts[0] == counts[1]


def test_does_not_touch_original_rows(imbalanced_data):
    X, y = imbalanced_data
    X_res, y_res = SimpleSMOTE(k_neighbors=5, random_state=0).fit_resample(X, y)
    assert np.array_equal(X_res[:200], X)
    assert np.array_equal(y_res[:200], y)


def test_synthetic_points_stay_near_minority_class(imbalanced_data):
    X, y = imbalanced_data
    X_res, y_res = SimpleSMOTE(k_neighbors=5, random_state=0).fit_resample(X, y)
    synthetic = X_res[len(X):]
    assert synthetic.mean() > 2.5


def test_balanced_input_generates_nothing():
    X = np.random.default_rng(1).normal(size=(40, 3))
    y = np.array([0] * 20 + [1] * 20)
    X_res, y_res = SimpleSMOTE(random_state=1).fit_resample(X, y)
    assert len(X_res) == len(X)


def test_rejects_non_binary_input():
    X = np.zeros((30, 2))
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    with pytest.raises(ValueError):
        SimpleSMOTE().fit_resample(X, y)

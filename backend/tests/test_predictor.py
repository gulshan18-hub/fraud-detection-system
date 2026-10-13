"""
Tests for app/ml/model_loader.py and app/ml/predictor.py.

Run (from backend/, after `cd ../ml && python -m src.train`):
    pytest tests/test_predictor.py
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.ml.model_loader import load_model_artifacts
from app.ml.predictor import predict_proba, predict_proba_batch
from app.services.preprocessing_service import build_feature_row


def test_loaded_model_has_expected_metadata_fields(loaded_model):
    for key in ("model_name", "features", "risk_thresholds", "default_feature_values"):
        assert key in loaded_model.metadata


def test_missing_artifacts_raise_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_artifacts(model_dir=Path(tmp_path))


def test_predict_proba_returns_valid_probability(loaded_model):
    features = build_feature_row(
        {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC"},
        defaults=loaded_model.metadata.get("default_feature_values"),
    )
    proba = predict_proba(loaded_model, features)
    assert isinstance(proba, float)
    assert 0.0 <= proba <= 1.0


def test_predict_proba_raises_on_missing_feature(loaded_model):
    with pytest.raises(ValueError):
        predict_proba(loaded_model, {"amount": 100})


def test_large_unusual_amount_scores_higher_than_typical_transaction(loaded_model):
    defaults = loaded_model.metadata.get("default_feature_values")
    typical = build_feature_row({"amount": 45, "transaction_type": "PAYMENT", "location": "NYC"}, defaults=defaults)
    unusual = build_feature_row(
        {"amount": 9800, "transaction_type": "TRANSFER", "location": "NYC", "is_foreign_transaction": True,
         "account_age_days": 2, "num_transactions_last_24h": 10},
        defaults=defaults,
    )
    assert predict_proba(loaded_model, unusual) > predict_proba(loaded_model, typical)


def test_batch_matches_single_row_predictions(loaded_model):
    # The whole point of vectorizing is that it must return IDENTICAL
    # numbers to one-row-at-a-time scoring, just faster.
    defaults = loaded_model.metadata.get("default_feature_values")
    rows = [
        {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC"},
        {"amount": 5000, "transaction_type": "TRANSFER", "location": "Dubai", "is_foreign_transaction": True},
        {"amount": 20, "transaction_type": "DEBIT", "location": "Chicago"},
    ]
    features_list = [build_feature_row(r, defaults=defaults) for r in rows]

    individually = [predict_proba(loaded_model, f) for f in features_list]
    batched = predict_proba_batch(loaded_model, features_list)

    assert len(batched) == len(individually)
    for a, b in zip(individually, batched):
        assert a == pytest.approx(b, abs=1e-9)


def test_batch_of_empty_list_returns_empty_list(loaded_model):
    assert predict_proba_batch(loaded_model, []) == []


def test_batch_raises_on_row_missing_a_feature(loaded_model):
    defaults = loaded_model.metadata.get("default_feature_values")
    good = build_feature_row({"amount": 100, "transaction_type": "PAYMENT", "location": "NYC"}, defaults=defaults)
    bad = {"amount": 50}  # missing everything else
    with pytest.raises(ValueError):
        predict_proba_batch(loaded_model, [good, bad])

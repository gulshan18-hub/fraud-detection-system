"""
Tests for app/services/explanation_service.py.

Run (from backend/, after `cd ../ml && python -m src.train`):
    pytest tests/test_explanation_service.py
"""
from __future__ import annotations

from app.services.explanation_service import explain_prediction
from app.services.preprocessing_service import build_feature_row


def _features(loaded_model, **overrides):
    raw = {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC", **overrides}
    return build_feature_row(raw, defaults=loaded_model.metadata.get("default_feature_values"))


def test_returns_at_most_top_n_factors(loaded_model):
    factors = explain_prediction(loaded_model, _features(loaded_model), top_n=3)
    assert 0 < len(factors) <= 3


def test_every_factor_has_the_documented_shape(loaded_model):
    for factor in explain_prediction(loaded_model, _features(loaded_model)):
        assert factor["contribution"] in ("High", "Medium", "Low")
        assert factor["direction"] in ("increases_risk", "decreases_risk")
        assert factor["feature"]
        assert "source" in factor


def test_unusually_large_amount_is_flagged_as_increasing_risk(loaded_model):
    factors = explain_prediction(loaded_model, _features(loaded_model, amount=25000), top_n=8)
    amount_factor = next((f for f in factors if f["feature"].lower() == "amount"), None)
    assert amount_factor is not None
    assert amount_factor["direction"] == "increases_risk"


def test_risky_transaction_type_is_flagged_as_increasing_risk(loaded_model):
    factors = explain_prediction(
        loaded_model, _features(loaded_model, transaction_type="TRANSFER"), top_n=8
    )
    type_factor = next((f for f in factors if f["feature"].lower() == "transaction type"), None)
    assert type_factor is not None
    assert type_factor["direction"] == "increases_risk"


def test_safe_transaction_type_is_flagged_as_decreasing_risk(loaded_model):
    factors = explain_prediction(
        loaded_model, _features(loaded_model, transaction_type="DEBIT"), top_n=8
    )
    type_factor = next((f for f in factors if f["feature"].lower() == "transaction type"), None)
    assert type_factor is not None
    assert type_factor["direction"] == "decreases_risk"


def test_default_filled_fields_are_not_flagged_as_anomalies(loaded_model):
    # Regression test for the bug this project caught: an unknown customer's
    # typical spend must not be defaulted to the transaction's own (huge)
    # amount, which used to make the *default itself* look like a wild outlier.
    factors = explain_prediction(loaded_model, _features(loaded_model, amount=2500), top_n=8)
    avg_factor = next((f for f in factors if "customer avg amount" in f["feature"].lower()), None)
    if avg_factor is not None:
        assert avg_factor["contribution"] == "Low"

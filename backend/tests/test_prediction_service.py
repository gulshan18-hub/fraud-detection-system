"""
Tests for app/services/prediction_service.py.

Run (from backend/, after `cd ../ml && python -m src.train`):
    pytest tests/test_prediction_service.py
"""
from __future__ import annotations

import pytest

from app.services.prediction_service import run_batch_predictions, run_prediction


def test_run_prediction_returns_complete_response_shape(loaded_model):
    result = run_prediction(loaded_model, {"amount": 2500, "transaction_type": "TRANSFER", "location": "Delhi"})
    for key in (
        "transaction_id", "prediction", "fraud_probability", "risk_level",
        "important_factors", "transaction_details", "prediction_timestamp",
        "explanation_summary", "model_version",
    ):
        assert key in result


def test_prediction_label_matches_probability_thresholds(loaded_model):
    from app.config import RISK_HIGH_MIN, RISK_LOW_MAX

    result = run_prediction(loaded_model, {"amount": 500, "transaction_type": "PAYMENT", "location": "NYC"})
    prob = result["fraud_probability"]
    if prob >= RISK_HIGH_MIN:
        assert result["prediction"] == "fraudulent" and result["risk_level"] == "HIGH"
    elif prob >= RISK_LOW_MAX:
        assert result["prediction"] == "suspicious" and result["risk_level"] == "MEDIUM"
    else:
        assert result["prediction"] == "legitimate" and result["risk_level"] == "LOW"


def test_important_factors_are_never_empty(loaded_model):
    result = run_prediction(loaded_model, {"amount": 3000, "transaction_type": "CASH_OUT", "location": "Lagos"})
    assert len(result["important_factors"]) > 0


def test_explanation_never_claims_certainty():
    from app.services.prediction_service import _summarize

    summary = _summarize("fraudulent", [{"feature": "Amount", "contribution": "High"}])
    banned_phrases = ["is fraud", "proves", "guaranteed", "certainly"]
    assert not any(phrase in summary.lower() for phrase in banned_phrases)


def test_auto_generated_transaction_ids_are_unique(loaded_model):
    results = [
        run_prediction(loaded_model, {"amount": 10 + i, "transaction_type": "PAYMENT", "location": "NYC"})
        for i in range(20)
    ]
    ids = [r["transaction_id"] for r in results]
    assert len(set(ids)) == len(ids)


def test_unknown_transaction_type_is_rejected_not_silently_scored(loaded_model):
    with pytest.raises(ValueError):
        run_prediction(loaded_model, {"amount": 100, "transaction_type": "TRANSFERR", "location": "NYC"})


def test_transaction_type_matching_is_case_insensitive(loaded_model):
    result = run_prediction(loaded_model, {"amount": 100, "transaction_type": "transfer", "location": "NYC"})
    assert result["transaction_details"]["transaction_type"] == "TRANSFER"


def test_unseen_location_is_still_scored(loaded_model):
    result = run_prediction(loaded_model, {"amount": 100, "transaction_type": "PAYMENT", "location": "Reykjavik"})
    assert 0.0 <= result["fraud_probability"] <= 1.0


# --- Batch ---------------------------------------------------------------

def test_run_batch_predictions_scores_every_valid_row(loaded_model):
    rows = [
        {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC"},
        {"amount": 5000, "transaction_type": "TRANSFER", "location": "Dubai"},
        {"amount": 20, "transaction_type": "DEBIT", "location": "Chicago"},
    ]
    results, errors = run_batch_predictions(loaded_model, rows)
    assert len(results) == 3
    assert errors == []
    assert all(r["prediction"] in ("legitimate", "suspicious", "fraudulent") for r in results)


def test_batch_skips_bad_rows_and_reports_them_with_row_numbers(loaded_model):
    rows = [
        {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC"},        # row 1: valid
        {"amount": -5, "transaction_type": "PAYMENT", "location": "NYC"},          # row 2: invalid amount
        {"amount": 200, "transaction_type": "NOT_A_TYPE", "location": "NYC"},      # row 3: unknown type
        {"amount": 50, "transaction_type": "DEBIT", "location": "LA"},             # row 4: valid
    ]
    results, errors = run_batch_predictions(loaded_model, rows)
    assert len(results) == 2
    assert [row_number for row_number, _ in errors] == [2, 3]


def test_batch_results_match_individually_scored_results(loaded_model):
    # The vectorized batch path must agree exactly with the single-row path.
    rows = [
        {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC"},
        {"amount": 9000, "transaction_type": "TRANSFER", "location": "Lagos", "is_foreign_transaction": True},
    ]
    batch_results, errors = run_batch_predictions(loaded_model, rows)
    assert errors == []
    individual_results = [run_prediction(loaded_model, r) for r in rows]
    for batch_r, individual_r in zip(batch_results, individual_results):
        assert batch_r["fraud_probability"] == pytest.approx(individual_r["fraud_probability"], abs=1e-9)
        assert batch_r["prediction"] == individual_r["prediction"]


def test_empty_batch_returns_no_results_and_no_errors(loaded_model):
    results, errors = run_batch_predictions(loaded_model, [])
    assert results == []
    assert errors == []


def test_all_invalid_batch_returns_only_errors(loaded_model):
    rows = [{"amount": -1, "transaction_type": "PAYMENT", "location": "NYC"}]
    results, errors = run_batch_predictions(loaded_model, rows)
    assert results == []
    assert len(errors) == 1

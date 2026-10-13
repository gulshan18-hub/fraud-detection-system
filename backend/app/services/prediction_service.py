"""
Orchestrates predictions end to end:
  resolve features (fill defaults) -> validate -> preprocess+predict -> risk bucket -> explain

Framework-agnostic on purpose (returns plain dicts, no FastAPI/Pydantic
imports) so it's directly unit-testable and reusable by both the single
and batch prediction routes. The API route layer (app/api/routes_prediction.py)
wraps these dicts in the Pydantic response schema and persists them via the DB layer.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.config import risk_bucket
from app.ml.model_loader import LoadedModel
from app.ml.predictor import predict_proba, predict_proba_batch
from app.services.explanation_service import explain_prediction
from app.services.preprocessing_service import build_feature_row


def run_prediction(loaded: LoadedModel, raw_input: dict, transaction_id: str | None = None) -> dict:
    features = build_feature_row(raw_input, defaults=loaded.metadata.get("default_feature_values"))
    _validate_known_transaction_type(loaded, features)
    probability = predict_proba(loaded, features)
    return _build_result(loaded, features, probability, transaction_id)


def run_batch_predictions(loaded: LoadedModel, rows: list[dict]) -> tuple[list[dict], list[tuple[int, str]]]:
    """Scores many transactions at once, vectorized (see predict_proba_batch
    for why that matters at this API's batch sizes).

    Returns (results, errors) where errors is a list of
    (1-based row number within `rows`, message) for rows that failed
    validation -- bad data, not a server fault -- so the caller can report
    exactly which rows were skipped and why, instead of silently dropping
    them or failing the whole batch over one bad row.
    """
    defaults = loaded.metadata.get("default_feature_values")
    features_list: list[dict] = []
    errors: list[tuple[int, str]] = []

    for row_number, raw in enumerate(rows, start=1):
        try:
            features = build_feature_row(raw, defaults=defaults)
            _validate_known_transaction_type(loaded, features)
        except ValueError as exc:
            errors.append((row_number, str(exc)))
            continue
        features_list.append(features)

    if not features_list:
        return [], errors

    probabilities = predict_proba_batch(loaded, features_list)
    results = [
        _build_result(loaded, features, probability)
        for features, probability in zip(features_list, probabilities)
    ]
    return results, errors


def _build_result(loaded: LoadedModel, features: dict, probability: float, transaction_id: str | None = None) -> dict:
    prediction, risk_level = risk_bucket(probability)
    factors = explain_prediction(loaded, features)
    return {
        "transaction_id": transaction_id or _generate_transaction_id(),
        "prediction": prediction,
        "fraud_probability": round(probability, 4),
        "risk_level": risk_level,
        "important_factors": factors,
        "transaction_details": features,
        "prediction_timestamp": datetime.now(timezone.utc),
        "explanation_summary": _summarize(prediction, factors),
        "model_version": loaded.metadata.get("model_version", "unknown"),
    }


def _generate_transaction_id() -> str:
    return f"TXN-{uuid.uuid4().hex[:12].upper()}"


def _validate_known_transaction_type(loaded: LoadedModel, features: dict) -> None:
    """transaction_type is a small closed vocabulary, so a value the model
    has never seen is almost certainly a typo ("TRANSFERR") or bad data --
    scoring it anyway would return a confident-looking but meaningless
    result. Open-ended fields (location, merchant_category) are handled
    differently on purpose: new values there are normal in production and
    the preprocessing pipeline is configured to tolerate them."""
    known = loaded.metadata.get("category_risk_hints", {}).get("transaction_type")
    if known and features["transaction_type"] not in known:
        raise ValueError(
            f"Unknown transaction_type '{features['transaction_type']}'. "
            f"Expected one of: {sorted(known)}."
        )


def _summarize(prediction: str, factors: list[dict]) -> str:
    if not factors:
        return f"Model-predicted risk level: {prediction}."
    top = factors[0]
    if prediction == "fraudulent":
        return (
            f"High fraud risk, primarily driven by {top['feature'].lower()} "
            f"({top['contribution'].lower()} contribution) differing from typical transaction patterns."
        )
    if prediction == "suspicious":
        return (
            f"Some risk factors present, most notably {top['feature'].lower()} "
            f"({top['contribution'].lower()} contribution) -- flagged for review rather than auto-blocked."
        )
    return "No strong risk factors detected; consistent with typical transaction patterns."

"""
POST /predict and POST /predict/batch.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.config import MAX_BATCH_ROWS, MAX_UPLOAD_SIZE_MB
from app.database import get_db
from app.ml.model_loader import LoadedModel
from app.models.db_models import TransactionRecord
from app.schemas.transaction import BatchPredictionSummary, PredictionResponse, TransactionInput
from app.services.prediction_service import run_batch_predictions, run_prediction
from app.services.preprocessing_service import parse_batch_csv

router = APIRouter(tags=["prediction"])
logger = logging.getLogger("fraud_api.routes.prediction")

MAX_SKIPPED_EXAMPLES = 5


def get_loaded_model(request: Request) -> LoadedModel:
    loaded = getattr(request.app.state, "model", None)
    if loaded is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Train a model and restart the API.")
    return loaded


def _to_record(result: dict) -> TransactionRecord:
    details = result["transaction_details"]
    return TransactionRecord(
        transaction_id=result["transaction_id"],
        amount=details.get("amount"),
        transaction_type=details.get("transaction_type"),
        location=details.get("location"),
        merchant_category=details.get("merchant_category"),
        is_foreign_transaction=details.get("is_foreign_transaction"),
        account_age_days=details.get("account_age_days"),
        customer_avg_amount_30d=details.get("customer_avg_amount_30d"),
        num_transactions_last_24h=details.get("num_transactions_last_24h"),
        hour_of_day=details.get("hour_of_day"),
        prediction=result["prediction"],
        fraud_probability=result["fraud_probability"],
        risk_level=result["risk_level"],
        top_factors=result["important_factors"],
        model_version=result["model_version"],
    )


def _commit(db: Session, context: str) -> None:
    try:
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to persist %s", context)
        raise


@router.post("/predict", response_model=PredictionResponse)
def predict_single(
    payload: TransactionInput,
    db: Session = Depends(get_db),
    loaded: LoadedModel = Depends(get_loaded_model),
):
    try:
        result = run_prediction(loaded, payload.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc

    logger.info("predict transaction_id=%s prediction=%s risk=%s",
                result["transaction_id"], result["prediction"], result["risk_level"])
    db.add(_to_record(result))
    _commit(db, f"transaction {result['transaction_id']}")
    return result


@router.post("/predict/batch", response_model=BatchPredictionSummary)
async def predict_batch(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    loaded: LoadedModel = Depends(get_loaded_model),
):
    if file.filename and not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB limit.")

    try:
        df = parse_batch_csv(contents)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(status_code=413, detail=f"CSV exceeds the {MAX_BATCH_ROWS:,} row limit.")

    try:
        # Vectorized: one preprocessing + model call for the whole batch,
        # not one per row -- see predict_proba_batch's docstring for why
        # that's roughly 500x faster per row at this endpoint's batch sizes.
        results, errors = run_batch_predictions(loaded, df.to_dict(orient="records"))
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed.") from exc

    if not results:
        detail = "No rows could be processed from the uploaded CSV."
        if errors:
            detail += f" Row {errors[0][0]}: {errors[0][1]}"
        raise HTTPException(status_code=422, detail=detail)

    for result in results:
        db.add(_to_record(result))
    # One commit for the whole batch: far fewer round trips than committing
    # per row, and all-or-nothing -- a mid-batch failure can't leave a
    # partially-persisted batch behind.
    _commit(db, f"batch of {len(results)} transactions")

    counts = {"fraudulent": 0, "suspicious": 0, "legitimate": 0}
    for r in results:
        counts[r["prediction"]] += 1

    # Row numbers shown to the person start at 2, matching what they'd see
    # in a spreadsheet (row 1 is the header).
    skipped_examples = [f"Row {row_number + 1}: {message}" for row_number, message in errors[:MAX_SKIPPED_EXAMPLES]]

    logger.info("batch predict rows=%d scored=%d skipped=%d fraud=%d",
                len(df), len(results), len(errors), counts["fraudulent"])

    return {
        "total_transactions": len(results),
        "fraudulent_count": counts["fraudulent"],
        "suspicious_count": counts["suspicious"],
        "legitimate_count": counts["legitimate"],
        "skipped_count": len(errors),
        "skipped_examples": skipped_examples,
        "results": results,
    }

"""
GET /model/info -- model name, version, training date, features, and
evaluation metrics, for the frontend's "Model Information" page.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from app.ml.model_loader import LoadedModel
from app.schemas.transaction import ModelInfoResponse

router = APIRouter(tags=["model"])


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(request: Request):
    loaded: LoadedModel = getattr(request.app.state, "model", None)
    if loaded is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    metadata = loaded.metadata
    return {
        "model_name": metadata.get("model_name", "unknown"),
        "model_version": metadata.get("model_version", "unknown"),
        "trained_at": metadata.get("trained_at", "unknown"),
        "features": metadata.get("features", []),
        "test_metrics": metadata.get("test_metrics", {}),
        "risk_thresholds": metadata.get("risk_thresholds", {}),
        "global_feature_importance": metadata.get("global_feature_importance", []),
    }

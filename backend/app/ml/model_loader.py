"""
Loads the trained model, preprocessing pipeline, and metadata produced by
ml/src/train.py. The API loads these ONCE at startup (see main.py's
lifespan handler) and never retrains — training is a separate, offline
step (see ml/src/train.py). If artifacts are missing, the API still
starts (so /health works for orchestration probes) but /predict returns
503 until a model is trained and the API restarted.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib

from app.config import MODEL_DIR, MODEL_FILENAME, PREPROCESSOR_FILENAME, METADATA_FILENAME

logger = logging.getLogger("fraud_api.model_loader")


@dataclass
class LoadedModel:
    model: Any
    preprocessor: Any
    metadata: dict


def load_model_artifacts(model_dir: Optional[Path] = None) -> LoadedModel:
    model_dir = model_dir or MODEL_DIR
    model_path = model_dir / MODEL_FILENAME
    preprocessor_path = model_dir / PREPROCESSOR_FILENAME
    metadata_path = model_dir / METADATA_FILENAME

    missing = [p for p in (model_path, preprocessor_path, metadata_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(str(p) for p in missing) +
            ". Run the training pipeline first: `cd ml && python -m src.train`, "
            "or check the MODEL_DIR environment variable."
        )

    logger.info("Loading model artifacts from %s", model_dir)
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    with open(metadata_path) as f:
        metadata = json.load(f)

    logger.info(
        "Loaded model=%s technique=%s version=%s trained_at=%s",
        metadata.get("model_name"), metadata.get("imbalance_technique"),
        metadata.get("model_version"), metadata.get("trained_at"),
    )
    return LoadedModel(model=model, preprocessor=preprocessor, metadata=metadata)

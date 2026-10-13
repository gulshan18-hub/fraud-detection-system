"""
Central configuration for the fraud-detection ML pipeline.

All paths are resolved relative to this file's location, so the code runs
identically regardless of the machine or the working directory it's
launched from (no machine-specific hardcoded paths). Anything that might
reasonably differ between environments — thresholds, paths — is
overridable via environment variables rather than baked into the code.
"""
from __future__ import annotations

import os
from pathlib import Path

# ml/src/config.py -> ml/src -> ml -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RANDOM_SEED = 42

# --- Data ---------------------------------------------------------------
DATA_RAW_PATH = Path(os.getenv("DATA_RAW_PATH", str(PROJECT_ROOT / "data" / "raw" / "transactions.csv")))
DATA_PROCESSED_DIR = Path(os.getenv("DATA_PROCESSED_DIR", str(PROJECT_ROOT / "data" / "processed")))

# --- Model artifacts ------------------------------------------------------
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "ml" / "models")))
MODEL_FILENAME = "fraud_model.joblib"
PREPROCESSOR_FILENAME = "preprocessing_pipeline.joblib"
METADATA_FILENAME = "model_metadata.json"

# --- Reports ---------------------------------------------------------------
REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Risk thresholds, applied to fraud_probability at inference time -----
#   prob <  RISK_LOW_MAX                  -> "legitimate" / LOW
#   RISK_LOW_MAX <= prob < RISK_HIGH_MIN  -> "suspicious"  / MEDIUM
#   prob >= RISK_HIGH_MIN                 -> "fraudulent"  / HIGH
#
# Configurable via env vars so risk appetite can be tuned per deployment
# without touching code. This is the ONLY place these numbers should live;
# the backend (Stage 8) will read the same env vars rather than
# redeclaring the numbers.
RISK_LOW_MAX = float(os.getenv("RISK_LOW_MAX", "0.30"))
RISK_HIGH_MIN = float(os.getenv("RISK_HIGH_MIN", "0.70"))

# --- Training --------------------------------------------------------------
TEST_SIZE = 0.2
SMOTE_K_NEIGHBORS = 5

# --- Feature schema ----------------------------------------------------
# Single source of truth for which raw columns the model consumes, so
# training and inference (backend) can never silently disagree.
NUMERIC_FEATURES = [
    "amount",
    "account_age_days",
    "customer_avg_amount_30d",
    "num_transactions_last_24h",
    "hour_of_day",
    "is_foreign_transaction",
]
CATEGORICAL_FEATURES = [
    "transaction_type",
    "merchant_category",
    "location",
]
TARGET = "is_fraud"
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def risk_bucket(probability: float) -> tuple[str, str]:
    """Map a fraud probability to (prediction_label, risk_level).

    This is the single function that turns a raw model score into the
    three-way business decision (legitimate / suspicious / fraudulent).
    The backend's prediction service calls the equivalent logic at
    inference time using the same threshold values.
    """
    if probability >= RISK_HIGH_MIN:
        return "fraudulent", "HIGH"
    if probability >= RISK_LOW_MAX:
        return "suspicious", "MEDIUM"
    return "legitimate", "LOW"

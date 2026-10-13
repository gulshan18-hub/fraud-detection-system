"""
Backend configuration, read from environment variables (see .env.example
at the repo root). No secrets are hardcoded; local-dev defaults let the
API start without a .env file, but real deployments should set these
explicitly via the environment (Docker Compose / cloud config), never in
code or in Git.

Deliberately plain stdlib (no Pydantic) so this module has zero
third-party dependencies and can be imported and unit-tested on its own.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]   # backend/
PROJECT_ROOT = BACKEND_ROOT.parent                     # repo root

# Loads repo-root/.env for local dev if present; a no-op (returns False,
# doesn't raise) if the file doesn't exist -- which is exactly the case
# inside Docker, where env vars come from docker-compose's `environment:`
# block instead. Never overrides a variable that's already set in the
# process environment, so Docker-provided values always win.
load_dotenv(PROJECT_ROOT / ".env")

# --- Database -------------------------------------------------------------
POSTGRES_USER = os.getenv("POSTGRES_USER", "fraud_app")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "changeme")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "fraud_detection")

# A full DATABASE_URL always wins if set (e.g. for managed cloud Postgres);
# otherwise it's assembled from the individual POSTGRES_* vars above.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
)

# --- Model artifacts --------------------------------------------------
# Defaults to ../ml/models, matching the repo layout for local dev. In
# Docker this is overridden (backend Dockerfile copies the artifacts to a
# fixed path and sets MODEL_DIR to match) — see the Docker stage.
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "ml" / "models")))
MODEL_FILENAME = "fraud_model.joblib"
PREPROCESSOR_FILENAME = "preprocessing_pipeline.joblib"
METADATA_FILENAME = "model_metadata.json"

# --- Risk thresholds -------------------------------------------------
# Same env var names as ml/src/config.py by convention, so a deployment
# can tune both services consistently -- but the two are NOT wired
# together by a shared import. Training and serving are separately
# deployable services on purpose (see root README, "design decisions"),
# so each defines its own copy of this small piece of config.
RISK_LOW_MAX = float(os.getenv("RISK_LOW_MAX", "0.30"))
RISK_HIGH_MIN = float(os.getenv("RISK_HIGH_MIN", "0.70"))

# --- App / CORS -----------------------------------------------------------
APP_NAME = "Fraud Detection API"
APP_VERSION = "1.0.0"
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

# --- Upload limits (batch CSV prediction) --------------------------------
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
MAX_BATCH_ROWS = int(os.getenv("MAX_BATCH_ROWS", "50000"))

# --- Pagination ------------------------------------------------------------
DEFAULT_PAGE_SIZE = int(os.getenv("DEFAULT_PAGE_SIZE", "20"))
MAX_PAGE_SIZE = int(os.getenv("MAX_PAGE_SIZE", "200"))

# --- Logging -------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def risk_bucket(probability: float) -> tuple[str, str]:
    """Map a fraud probability to (prediction_label, risk_level)."""
    if probability >= RISK_HIGH_MIN:
        return "fraudulent", "HIGH"
    if probability >= RISK_LOW_MAX:
        return "suspicious", "MEDIUM"
    return "legitimate", "LOW"

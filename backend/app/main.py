"""
FastAPI application entrypoint: assembles routers, CORS, logging, startup
model loading, and centralized error handling.

Run (from backend/, with the venv active):
    uvicorn app.main:app --reload --port 8000

IMPORTANT: this never trains a model. It only loads what
`cd ml && python -m src.train` already produced. If no trained model
exists yet, the API still starts (so /health and orchestration probes
work) but /predict and /predict/batch return 503 until one does.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import routes_analytics, routes_model, routes_prediction, routes_transactions
from app.config import APP_NAME, APP_VERSION, CORS_ORIGINS
from app.database import init_db
from app.logging_config import configure_logging
from app.ml.model_loader import load_model_artifacts
from app.schemas.transaction import HealthResponse

configure_logging()
logger = logging.getLogger("fraud_api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup ---
    try:
        init_db()
    except Exception:
        logger.exception(
            "Database initialization failed at startup (check DATABASE_URL / "
            "Postgres availability). The API will still start; DB-dependent "
            "endpoints will error until this is resolved."
        )

    try:
        app.state.model = load_model_artifacts()
    except FileNotFoundError as exc:
        logger.error("No trained model found at startup: %s", exc)
        app.state.model = None

    yield
    # --- shutdown --- nothing to clean up yet; placeholder for future
    # connection pools / background workers (see README future improvements).


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Predicts whether financial transactions are legitimate, suspicious, or fraudulent.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Catches anything not already handled as an HTTPException elsewhere
    # (FastAPI/Starlette resolve the more specific HTTPException handler
    # first, so this only fires for genuinely unexpected errors). Never
    # leak internal stack traces to callers (spec section 15).
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health():
    return {"status": "healthy", "model_loaded": getattr(app.state, "model", None) is not None}


app.include_router(routes_prediction.router)
app.include_router(routes_transactions.router)
app.include_router(routes_model.router)
app.include_router(routes_analytics.router)

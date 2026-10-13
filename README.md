# Fraud Detection System

A production-style, end-to-end system for detecting potentially
fraudulent financial transactions: a trained ML pipeline, a FastAPI
backend backed by PostgreSQL, and a React dashboard for analysts to
review individual and batch predictions.

## Table of contents

1. [Project overview](#project-overview)
2. [Problem statement](#problem-statement)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Dataset](#dataset)
6. [ML methodology](#ml-methodology)
7. [EDA](#eda)
8. [Model comparison](#model-comparison)
9. [Evaluation metrics](#evaluation-metrics)
10. [API documentation](#api-documentation)
11. [Screenshots](#screenshots)
12. [Local installation](#local-installation)
13. [Docker instructions](#docker-instructions)
14. [Environment variables](#environment-variables)
15. [Testing](#testing)
16. [Deployment](#deployment)
17. [Future improvements](#future-improvements)
18. [A note on how this was built](#a-note-on-how-this-was-built)

---

## Project overview

Given a transaction (amount, type, location, and optional context), the
system predicts one of three outcomes -- **legitimate**, **suspicious**,
or **fraudulent** -- and returns a fraud probability, a risk level, the
model-based factors that most influenced the prediction, and the full
transaction record, stored for later review. It supports both single
transactions (a dashboard form) and batch CSV uploads.

## Problem statement

Fraud is rare -- typically a few percent of transactions at most -- which
makes it a hard classification problem in a specific way: a model that
predicts "legitimate" for everything looks highly accurate while being
useless. The system is built around that constraint throughout: model
selection uses PR-AUC and recall rather than accuracy, the training
pipeline compares class-weighting against SMOTE oversampling, and the
API's risk thresholds are a separate, explicitly configurable business
decision from which model got deployed.

## Features

- Single-transaction prediction with a minimal required input (amount,
  type, location) and optional context fields that improve accuracy
- Batch CSV prediction with per-row validation, a summary of outcomes,
  and a downloadable results file
- Transaction history with search, risk/prediction/date filtering, and
  pagination
- A dashboard and analytics view: volume trend, risk distribution, fraud
  rate by transaction type, probability distribution, global feature
  importance
- Model information page: version, training date, features, held-out
  metrics, confusion matrix
- Every prediction is explained as model-based risk factors (SHAP where
  available, a documented transparent fallback otherwise) -- never
  presented as proof of fraud

## Architecture

```mermaid
flowchart LR
    subgraph Client
        FE[React + Vite dashboard]
    end
    subgraph API["FastAPI backend"]
        EP["/predict, /predict/batch,\n/transactions, /model/info, /analytics"]
        SVC["Services: preprocessing,\nprediction, explanation"]
        ML["ml/model_loader.py\nml/predictor.py"]
    end
    DB[(PostgreSQL)]
    ART["ml/models/\nfraud_model.joblib\npreprocessing_pipeline.joblib\nmodel_metadata.json"]

    FE -- HTTPS/JSON --> EP
    EP --> SVC
    SVC --> ML
    ML -. loads at startup, read-only .-> ART
    SVC -- SQLAlchemy --> DB

    subgraph Training["Offline training (separate from serving)"]
        DATA[(data/raw/transactions.csv)] --> PREP[ml/src/preprocessing.py]
        PREP --> TRAIN[ml/src/train.py:\ntrain, compare, select]
        TRAIN --> ART
    end
```

The training pipeline (`ml/`) and the serving API (`backend/`) are
separate, independently deployable things on purpose: the API only ever
*loads* a model (`ml/src/model_loader.py` / the API startup lifespan in
`backend/app/main.py`), it never trains one. Retraining and redeploying
the model doesn't require rebuilding or redeploying the API image -- see
`docker-compose.yml`, which mounts `ml/models/` into the backend
container rather than baking it in.

Batch prediction follows the same path as the single-prediction flow,
just vectorized: `POST /predict/batch` parses and validates the CSV, runs
one preprocessing + model call across the whole batch (not one per row --
see `app/ml/predictor.py`'s `predict_proba_batch` for why that's roughly
500x faster per row at this API's batch-size ceiling than looping), then
persists all rows in a single database commit and returns a summary plus
a per-row results table the frontend can also export as CSV.

## Dataset

No real labeled fraud dataset is bundled with this project. Instead,
`ml/src/generate_synthetic_data.py` generates a realistic one with a
known, learnable fraud pattern -- transaction type, amount relative to
typical spend, foreign-transaction flag, account age, and velocity all
contribute to fraud likelihood, at a realistic ~2-3% base rate. This
keeps the whole pipeline runnable with zero setup, while being a drop-in
replacement point: swap in a real dataset (e.g. a Kaggle credit-card-fraud
or PaySim-style export) by pointing `DATA_RAW_PATH` at it, as long as it
has the columns documented in `data/README.md` and `ml/src/config.py`.

## ML methodology

```
data/raw/transactions.csv
        |
        v
ml/src/preprocessing.py    (ColumnTransformer: impute -> scale numeric,
        |                    impute -> one-hot categorical; the SAME
        |                    fitted object is used at training and
        |                    inference time, never two parallel paths)
        v
ml/src/train.py
  - stratified train/test split
  - two imbalance-handling techniques per model: class weighting (sample_weight)
    and SMOTE oversampling (training data only, never test data)
  - 3 model families x 2 techniques = 6 candidates compared
  - select by PR-AUC, not accuracy (see "Model comparison" below)
  - compute global feature importance (SHAP, or a documented fallback)
  - compute per-category historical fraud rates and population-typical
    defaults, saved into model_metadata.json for the API to use
        v
ml/models/fraud_model.joblib, preprocessing_pipeline.joblib, model_metadata.json
        v
backend/app/ml/model_loader.py loads these ONCE at API startup; the API
never retrains.
```

**On the two optional dependencies this environment couldn't install**
(xgboost, imbalanced-learn -- see [note below](#a-note-on-how-this-was-built)):
`train.py` always tries the real library first and only falls back to a
documented substitute (scikit-learn's `HistGradientBoostingClassifier`;
an in-house SMOTE implementation with an identical `fit_resample`
interface) if the import fails, logging which path it took into both the
console output and `model_metadata.json`. Installing the real packages
switches it back with no code changes.

## EDA

`ml/src/eda.py` produces `ml/reports/eda_summary.md` (shape, dtypes,
missing values, duplicates, class distribution, numeric summary stats,
IQR-based outlier counts, correlation with the target) and
`ml/reports/figures/` (class distribution, amount distribution, amount by
class, correlation matrix heatmap, fraud rate by transaction type).
Regenerate with `cd ml && python -m src.eda` after generating or
replacing the dataset.

## Model comparison

Generated fresh by every training run at `ml/reports/model_comparison.md`
(6 rows: 3 model families x {class-weighting, SMOTE}, ranked by PR-AUC).
On the bundled synthetic dataset, gradient boosting with class weighting
was selected, with meaningfully higher PR-AUC than the alternatives at
comparable recall -- see that file for the exact numbers from your run,
since they depend on which optional libraries are installed and the
dataset used.

**Why rank by PR-AUC instead of accuracy:** at a ~2-3% fraud rate, a
model that predicts "legitimate" for every transaction scores roughly
97-98% accuracy while catching zero fraud. PR-AUC (precision-recall area
under the curve) stays meaningful under heavy class imbalance in a way
raw accuracy doesn't.

**The false-positive / false-negative trade-off:** a missed fraudulent
transaction (false negative) is typically far more costly than a false
alarm on a legitimate one (false positive) -- a false positive costs a
manual review step; a false negative is the thing the whole system exists
to prevent. Model *selection* (which trained model gets deployed) and
*risk thresholds* (`RISK_LOW_MAX` / `RISK_HIGH_MIN`, which turn a
probability into LOW/MEDIUM/HIGH for the UI) are deliberately separate
decisions -- see `ml/src/config.py` and `backend/app/config.py` -- so the
operating point can be retuned without retraining anything.

## Evaluation metrics

For every candidate: accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
and a confusion matrix. The selected model's metrics are served at
runtime via `GET /model/info` and shown on the frontend's Model
Information page, so what's deployed and how it was evaluated are never
out of sync with each other.

## API documentation

Interactive docs (Swagger UI, generated from the Pydantic schemas) are
available at `/docs` once the backend is running. Summary:

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + whether a model is loaded |
| POST | `/predict` | Score one transaction (JSON body) |
| POST | `/predict/batch` | Score a CSV of transactions (multipart upload) |
| GET | `/transactions` | Paginated, filterable transaction history |
| GET | `/transactions/{transaction_id}` | Full detail for one transaction |
| GET | `/model/info` | Deployed model's name, version, metrics, thresholds |
| GET | `/analytics` | Aggregate stats for the dashboard/analytics pages |

`POST /predict` minimal request (matches the original spec exactly):

```json
{"amount": 2500, "transaction_type": "TRANSFER", "location": "Delhi"}
```

returns (abbreviated):

```json
{
  "transaction_id": "TXN-A1B2C3D4E5F6",
  "prediction": "fraudulent",
  "fraud_probability": 0.74,
  "risk_level": "HIGH",
  "important_factors": [
    {"feature": "Amount", "contribution": "High", "direction": "increases_risk",
     "detail": "2500 is about 3.2 standard deviations above the typical value.",
     "source": "shap"}
  ],
  "transaction_details": { "...": "the fully-resolved feature row, including any defaults used" },
  "prediction_timestamp": "2026-01-01T12:00:00Z",
  "explanation_summary": "High fraud risk, primarily driven by amount ...",
  "model_version": "1.0.0"
}
```

Only `amount`, `transaction_type`, and `location` are required; every
other field gets a population-typical default (computed from the
training data, documented in `backend/app/services/preprocessing_service.py`)
if omitted.

## Screenshots

Not included -- this project was built in a sandboxed environment with no
way to actually run a browser against the live app (see
["A note on how this was built"](#a-note-on-how-this-was-built)). Once
you have the stack running (`docker compose up --build` or the local
dev steps below), each of the six pages is reachable from the sidebar:
Dashboard, Single Transaction, Batch Prediction, Transaction History,
Analytics, Model Information.

## Local installation

```bash
# 1. ML pipeline -- produces the model the backend loads
cd ml
pip install -r requirements.txt
python -m src.generate_synthetic_data
python -m src.eda            # optional, produces EDA report + figures
python -m src.train

# 2. Backend
cd ../backend
pip install -r requirements.txt
cp ../.env.example ../.env   # edit with real Postgres credentials
uvicorn app.main:app --reload --port 8000

# 3. Frontend (separate terminal)
cd ../frontend
npm install
cp .env.example .env
npm run dev
```

Open http://localhost:5173. See [Environment variables](#environment-variables)
for what to put in `.env`, and the "Common errors and fixes" tables in
each component's section below if something doesn't come up cleanly.

## Docker instructions

```bash
# Train first -- Docker deliberately doesn't do this step (see
# "IMPORTANT ML ENGINEERING REQUIREMENT" in ml/src/train.py)
cd ml && pip install -r requirements.txt
python -m src.generate_synthetic_data && python -m src.train
cd ..

docker compose up --build
```

Brings up PostgreSQL, the backend, and the frontend together. Frontend:
http://localhost:5173. Backend docs: http://localhost:8000/docs. The
backend mounts `ml/models/` read-only rather than baking it into the
image, so retraining doesn't require a rebuild. `VITE_API_BASE_URL` is
baked into the frontend's JS bundle at *build* time (a Vite/browser
constraint) -- the default (`http://localhost:8000`) is correct for
running everything on one machine; override it via `--build-arg` if the
backend will be reachable elsewhere.

| Symptom | Cause | Fix |
|---|---|---|
| `backend` container keeps restarting / unhealthy | No trained model in `ml/models/` | Run the training step above before `docker compose up` |
| Frontend loads but every page errors | `VITE_API_BASE_URL` baked in at build time doesn't match where the backend actually is | Rebuild: `docker compose build --build-arg VITE_API_BASE_URL=... frontend` |
| CORS error in the browser console | Frontend origin not in the backend's `CORS_ORIGINS` | Add it via the env var and restart the backend |
| Permission denied reading model files in the container | Host `ml/models/*.joblib` not world-readable | Re-run training (default file permissions are world-readable) or `chmod -R a+r ml/models` |

(Two `.dockerignore` files -- `backend/.dockerignore` and
`frontend/.dockerignore` -- not one at the repo root: each service builds
from its own subdirectory as its Docker context, and Docker only honors
a `.dockerignore` sitting in the context itself.)

## Environment variables

All documented in `.env.example` (backend/ML) and `frontend/.env.example`
(frontend). Never commit a real `.env` -- it's git-ignored.

| Variable | Used by | Purpose |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_HOST` / `POSTGRES_PORT` / `POSTGRES_DB` | backend | Database connection (or set `DATABASE_URL` directly) |
| `MODEL_DIR` | backend, ml | Where trained model artifacts live |
| `RISK_LOW_MAX` / `RISK_HIGH_MIN` | backend, ml | Probability thresholds for legitimate/suspicious/fraudulent |
| `CORS_ORIGINS` | backend | Comma-separated allowed frontend origins |
| `MAX_UPLOAD_SIZE_MB` / `MAX_BATCH_ROWS` | backend | Batch CSV upload limits |
| `DEFAULT_PAGE_SIZE` / `MAX_PAGE_SIZE` | backend | Transaction history pagination |
| `LOG_LEVEL` | backend | Logging verbosity |
| `DATA_RAW_PATH` / `DATA_PROCESSED_DIR` | ml | Dataset location (configurable, no hardcoded paths) |
| `VITE_API_BASE_URL` | frontend | Backend URL (baked in at build time) |

## Testing

```bash
# ML pipeline tests (from repo root)
cd ml && pip install -r requirements.txt && cd ..
pytest tests/ -v

# Backend tests (from backend/) -- unit tests for preprocessing, model
# loading, prediction, explanation, and batch vectorization run against
# the REAL trained model; HTTP-level tests run against a disposable
# SQLite database by default (set TEST_DATABASE_URL to point at a real
# Postgres instead, which is what CI does)
cd backend && pip install -r requirements.txt
pytest tests/ -v
```

Coverage by file: `test_data_generation.py`, `test_preprocessing.py`,
`test_smote_fallback.py` (ML pipeline); `test_preprocessing_service.py`
(request validation and defaults, including the NaN/CSV edge cases),
`test_predictor.py` (model loading, single + vectorized batch inference),
`test_prediction_service.py` (end-to-end orchestration, unknown-type
rejection, batch error reporting), `test_explanation_service.py`
(SHAP/heuristic explanations), `test_api.py` (every endpoint over real
HTTP, including pagination, filtering, batch CSV with partial failures,
and that internal errors never leak a stack trace).

`.github/workflows/tests.yml` runs all of this on every push/PR: trains a
model, tests the ML pipeline, hands the trained model to a backend job
that tests against a real Postgres service container (proving the
SQLite/Postgres portability the analytics endpoint was written for), and
separately typechecks + builds the frontend.

## Deployment

The pieces are built to be cloud-portable rather than tied to any one
platform:
- **Backend**: any container platform that runs a Docker image + gives it
  a `DATABASE_URL` (Cloud Run, ECS/Fargate, Azure Container Apps, Fly.io,
  Render, a Kubernetes Deployment...). Stateless aside from the mounted
  model directory, so it scales horizontally without extra coordination.
- **Database**: any managed PostgreSQL (RDS, Cloud SQL, Supabase, Neon...)
  -- just point `DATABASE_URL` at it.
- **Frontend**: the built `dist/` is static files; the nginx-based
  Dockerfile works anywhere, or skip it and deploy `dist/` to any static
  host (Vercel, Netlify, S3+CloudFront, Cloudflare Pages) and set
  `VITE_API_BASE_URL` to the deployed backend's URL at build time.
- **Model artifacts**: deployed independently of the API image (a
  read-only mount locally; an object-storage sync step or a baked-in
  image layer in the cloud, depending on how often you retrain) -- this
  is exactly what makes "retrain without redeploying the API" possible.

## Future improvements

Deliberately not built now, but the architecture doesn't block adding
them later:

- Real-time transaction streaming (Kafka) instead of request/response only
- Redis for caching / rate limiting
- MLflow for experiment tracking and model registry (the pieces are
  already there: `model_comparison.md`, `model_metadata.json`, a single
  `train.py` entry point)
- Data drift and model drift detection (the EDA script's statistics are a
  natural baseline to diff against)
- Authentication and role-based access control on the API
- Alert notifications (e.g. push HIGH-risk predictions to Slack/email)
- Kubernetes manifests alongside the existing docker-compose.yml
- Alembic migrations instead of `create_all()` for schema changes
- An OpenAPI-generated frontend client instead of the hand-maintained
  `frontend/src/api/types.ts`

## A note on how this was built

This project was built end-to-end in a sandboxed environment with **no
internet access** (no `pip`, `npm`, or `apt` installs beyond what was
already present) and **no Docker daemon**. That shaped a few things
worth knowing about honestly rather than glossing over:

- **ML pipeline**: fully executed and verified -- real data generated,
  real models trained and compared, real metrics in
  `ml/reports/model_comparison.md`.
- **Backend business logic** (defaults, inference, explanation, batch
  vectorization): dependency-light by design specifically so it could be
  executed too, against the real trained model. This caught and fixed
  real bugs along the way -- notably, an early version defaulted an
  unknown customer's typical spend to the transaction's own amount, which
  both hid the exact signal the model needs and produced a nonsense
  explanation; fixed to use population-typical defaults instead, which
  measurably changed predictions on the test cases used to catch it.
- **FastAPI/SQLAlchemy HTTP layer, the React frontend, and Docker**:
  fastapi/sqlalchemy/npm-registry-access/a Docker daemon weren't
  available, so these could not be execute-tested. Compensated with what
  verification *was* possible at each layer -- syntax-checking every
  file, a real TypeScript/esbuild toolchain for the frontend, YAML
  parsing and cross-checking every environment variable each service
  reads against what's actually set, and writing test suites (`test_api.py`)
  that are ready to run and should be run to confirm this layer, even
  though they couldn't be run here.
- Partway through, the sandbox's filesystem reset (a fresh container),
  losing some in-progress, not-yet-checkpointed work (a round of test
  writing and a batch-performance fix), which had to be redone. Finished
  deliverables had already been packaged and handed over before that
  point, so nothing delivered was lost -- just time.

If you find something this process didn't catch, that's exactly the risk
this section is flagging -- please open an issue or just fix it; nothing
here should be taken as "verified working" beyond what's described above
as actually executed.

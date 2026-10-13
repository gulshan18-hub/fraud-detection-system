"""Shared fixtures for the backend test suite."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

# Point at the real trained model artifacts produced by the ML pipeline,
# so these tests exercise real inference rather than a mock. If you
# haven't run `cd ml && python -m src.train` yet, these tests will skip
# with a clear message instead of failing confusingly.
os.environ.setdefault("MODEL_DIR", str(BACKEND_ROOT.parent / "ml" / "models"))

from app.ml.model_loader import load_model_artifacts  # noqa: E402


@pytest.fixture(scope="session")
def loaded_model():
    try:
        return load_model_artifacts()
    except FileNotFoundError:
        pytest.skip("No trained model found -- run `cd ml && python -m src.train` first.")


@pytest.fixture(scope="session")
def test_engine():
    """A disposable database for the HTTP-level tests. Defaults to a
    temp-file SQLite DB so `pytest` works with zero setup; set
    TEST_DATABASE_URL (CI does, pointing at a real Postgres service
    container) to run the exact same tests against the real target
    database instead -- this is what actually exercises the
    Postgres-vs-SQLite portability the analytics route was written for."""
    from sqlalchemy import create_engine

    url = os.getenv("TEST_DATABASE_URL", "sqlite:///./test_fraud_detection.db")
    engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
    yield engine
    engine.dispose()
    if url.startswith("sqlite:///./"):
        db_file = Path(url.replace("sqlite:///./", ""))
        db_file.unlink(missing_ok=True)


@pytest.fixture
def client(loaded_model, test_engine):
    """A TestClient wired to the test database and the real trained model
    (not a mock), with tables created fresh and dropped after each test so
    tests can't see each other's data."""
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    from app.database import Base, get_db
    from app.main import app

    Base.metadata.create_all(bind=test_engine)
    TestSessionLocal = sessionmaker(autoflush=False, bind=test_engine)

    def _override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.state.model = loaded_model

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)

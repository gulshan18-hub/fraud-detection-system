"""
SQLAlchemy engine/session setup. Reads DATABASE_URL from app.config (never
hardcoded -- see .env.example) and exposes get_db() as a FastAPI
dependency for request-scoped sessions.
"""
from __future__ import annotations

import logging

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import DATABASE_URL

logger = logging.getLogger("fraud_api.database")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autoflush=False, bind=engine)  # SQLAlchemy 2.0 has no autocommit mode to disable
Base = declarative_base()


def init_db() -> None:
    """Create tables if they don't exist yet. Called once at API startup
    (see main.py). This is fine for a scaffold project; a real deployment
    should switch to versioned migrations (Alembic) once the schema needs
    to evolve without dropping data -- see README future improvements."""
    from app.models import db_models  # noqa: F401  (registers models on Base.metadata)

    Base.metadata.create_all(bind=engine)
    logger.info("Database tables ensured (create_all).")


def get_db():
    """FastAPI dependency: yields a request-scoped session and always
    closes it, even if the request raises."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

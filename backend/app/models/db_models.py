"""
SQLAlchemy ORM model for stored predictions. One row per transaction that
has gone through /predict or /predict/batch -- this is both the
transaction history log and the source data for /analytics (added when
the frontend/analytics stage lands).
"""
from __future__ import annotations

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String
from sqlalchemy.sql import func

from app.database import Base


class TransactionRecord(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String, unique=True, index=True, nullable=False)

    # --- Transaction features (what was used for the prediction, after defaults) ---
    amount = Column(Float, nullable=False)
    transaction_type = Column(String, index=True, nullable=False)
    location = Column(String, index=True, nullable=False)
    merchant_category = Column(String, nullable=True)
    is_foreign_transaction = Column(Integer, nullable=True)
    account_age_days = Column(Integer, nullable=True)
    customer_avg_amount_30d = Column(Float, nullable=True)
    num_transactions_last_24h = Column(Integer, nullable=True)
    hour_of_day = Column(Integer, nullable=True)

    # --- Prediction output ---
    prediction = Column(String, index=True, nullable=False)   # legitimate | suspicious | fraudulent
    fraud_probability = Column(Float, nullable=False)
    risk_level = Column(String, index=True, nullable=False)    # LOW | MEDIUM | HIGH
    top_factors = Column(JSON, nullable=True)                   # explanation_service output
    model_version = Column(String, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)

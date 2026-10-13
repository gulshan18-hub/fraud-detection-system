"""
Pydantic request/response schemas -- the API's public contract. Kept
separate on purpose from both the DB model (app/models/db_models.py) and
the ML feature schema (ml/src/config.py): a caller's request shape, the
stored row shape, and the model's internal feature shape are three
different concerns that happen to overlap, not one shape reused three
times.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TransactionInput(BaseModel):
    """What a caller submits for a single prediction. Only amount,
    transaction_type, and location are required, matching the API spec;
    everything else is optional context that improves prediction quality
    when supplied (e.g. from batch CSV uploads with richer columns) and
    otherwise gets a population-typical default -- see
    services/preprocessing_service.py."""

    amount: float = Field(..., gt=0, description="Transaction amount, in the account's base currency")
    transaction_type: str = Field(..., description="e.g. PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT")
    location: str = Field(..., min_length=1)

    merchant_category: Optional[str] = Field(default=None, description="e.g. grocery, electronics, travel")
    is_foreign_transaction: Optional[bool] = None
    account_age_days: Optional[int] = Field(default=None, ge=0)
    customer_avg_amount_30d: Optional[float] = Field(default=None, ge=0)
    num_transactions_last_24h: Optional[int] = Field(default=None, ge=0)
    hour_of_day: Optional[int] = Field(default=None, ge=0, le=23)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"amount": 2500, "transaction_type": "TRANSFER", "location": "Delhi"}
        }
    )


class ContributingFactor(BaseModel):
    feature: str
    contribution: str                  # "High" | "Medium" | "Low"
    direction: str                       # "increases_risk" | "decreases_risk"
    detail: Optional[str] = None
    source: Optional[str] = None         # "shap" or a description of the fallback heuristic


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow the `model_version` field name below

    transaction_id: str
    prediction: str                       # legitimate | suspicious | fraudulent
    fraud_probability: float = Field(..., ge=0, le=1)
    risk_level: str                        # LOW | MEDIUM | HIGH
    important_factors: list[ContributingFactor]
    transaction_details: TransactionInput
    prediction_timestamp: datetime
    explanation_summary: str
    model_version: str


class BatchPredictionSummary(BaseModel):
    total_transactions: int
    fraudulent_count: int
    suspicious_count: int
    legitimate_count: int
    skipped_count: int = 0
    skipped_examples: list[str] = []
    results: list[PredictionResponse]


class TransactionRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    transaction_id: str
    amount: float
    transaction_type: str
    location: str
    merchant_category: Optional[str] = None
    prediction: str
    fraud_probability: float
    risk_level: str
    model_version: Optional[str] = None
    created_at: datetime


class TransactionDetailOut(TransactionRecordOut):
    is_foreign_transaction: Optional[int] = None
    account_age_days: Optional[int] = None
    customer_avg_amount_30d: Optional[float] = None
    num_transactions_last_24h: Optional[int] = None
    hour_of_day: Optional[int] = None
    top_factors: Optional[list[dict]] = None


class PaginatedTransactions(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[TransactionRecordOut]


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    trained_at: str
    features: list[str]
    test_metrics: dict
    risk_thresholds: dict
    global_feature_importance: list[dict]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool


class AnalyticsSummary(BaseModel):
    total_transactions: int
    fraudulent_count: int
    suspicious_count: int
    legitimate_count: int
    fraud_percentage: float


class TrendPoint(BaseModel):
    date: str
    total: int
    fraudulent: int
    suspicious: int
    legitimate: int


class TypeBreakdown(BaseModel):
    transaction_type: str
    total: int
    fraudulent: int
    fraud_rate: float


class ProbabilityBucket(BaseModel):
    bucket: str
    count: int


class AnalyticsResponse(BaseModel):
    summary: AnalyticsSummary
    risk_distribution: dict[str, int]
    trend: list[TrendPoint]
    by_transaction_type: list[TypeBreakdown]
    probability_distribution: list[ProbabilityBucket]


class ErrorResponse(BaseModel):
    detail: str

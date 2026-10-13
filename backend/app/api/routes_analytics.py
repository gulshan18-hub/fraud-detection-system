"""
GET /analytics -- aggregate stats for the Dashboard and Analytics pages
(trend over time, breakdown by transaction type, risk distribution,
probability distribution). Computed server-side via SQL aggregates rather
than shipping every transaction row to the client.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.db_models import TransactionRecord
from app.schemas.transaction import AnalyticsResponse

router = APIRouter(tags=["analytics"])

PROBABILITY_BUCKETS = [(i / 10, (i + 1) / 10) for i in range(10)]  # 0.0-0.1, 0.1-0.2, ..., 0.9-1.0


@router.get("/analytics", response_model=AnalyticsResponse)
def get_analytics(db: Session = Depends(get_db), days: int = Query(30, ge=1, le=365)):
    total = db.query(func.count(TransactionRecord.id)).scalar() or 0

    by_prediction = dict(
        db.query(TransactionRecord.prediction, func.count(TransactionRecord.id))
        .group_by(TransactionRecord.prediction)
        .all()
    )
    fraudulent = by_prediction.get("fraudulent", 0)
    suspicious = by_prediction.get("suspicious", 0)
    legitimate = by_prediction.get("legitimate", 0)

    summary = {
        "total_transactions": total,
        "fraudulent_count": fraudulent,
        "suspicious_count": suspicious,
        "legitimate_count": legitimate,
        "fraud_percentage": round((fraudulent / total * 100), 2) if total else 0.0,
    }

    risk_distribution = dict(
        db.query(TransactionRecord.risk_level, func.count(TransactionRecord.id))
        .group_by(TransactionRecord.risk_level)
        .all()
    )
    risk_distribution = {
        "LOW": risk_distribution.get("LOW", 0),
        "MEDIUM": risk_distribution.get("MEDIUM", 0),
        "HIGH": risk_distribution.get("HIGH", 0),
    }

    since = datetime.now(timezone.utc) - timedelta(days=days)
    # func.date() is portable across PostgreSQL (production) and SQLite
    # (the in-memory DB the test suite uses); Postgres's date_trunc() would
    # be Postgres-only. The two drivers return different Python types for
    # it (datetime.date vs. an ISO string), normalized just below.
    day_col = func.date(TransactionRecord.created_at).label("day")
    trend_rows = (
        db.query(day_col, TransactionRecord.prediction, func.count(TransactionRecord.id))
        .filter(TransactionRecord.created_at >= since)
        .group_by(day_col, TransactionRecord.prediction)
        .order_by(day_col)
        .all()
    )
    trend_by_day: dict[str, dict[str, int]] = {}
    for day, prediction, count in trend_rows:
        key = day if isinstance(day, str) else day.strftime("%Y-%m-%d")
        trend_by_day.setdefault(key, {"legitimate": 0, "suspicious": 0, "fraudulent": 0})
        trend_by_day[key][prediction] = count
    trend = [
        {
            "date": day,
            "total": sum(counts.values()),
            "fraudulent": counts["fraudulent"],
            "suspicious": counts["suspicious"],
            "legitimate": counts["legitimate"],
        }
        for day, counts in sorted(trend_by_day.items())
    ]

    type_rows = (
        db.query(
            TransactionRecord.transaction_type,
            func.count(TransactionRecord.id),
            func.sum(case((TransactionRecord.prediction == "fraudulent", 1), else_=0)),
        )
        .group_by(TransactionRecord.transaction_type)
        .all()
    )
    by_transaction_type = [
        {
            "transaction_type": t_type,
            "total": total_count,
            "fraudulent": fraud_count or 0,
            "fraud_rate": round((fraud_count or 0) / total_count, 4) if total_count else 0.0,
        }
        for t_type, total_count, fraud_count in type_rows
    ]

    # Bucketed in Python for simplicity at this scale; a high-volume deployment
    # would push this into SQL (e.g. Postgres width_bucket()) instead of
    # pulling every probability value into memory.
    probabilities = [p for (p,) in db.query(TransactionRecord.fraud_probability).all()]
    probability_distribution = []
    for low, high in PROBABILITY_BUCKETS:
        if high >= 1.0:
            count = sum(1 for p in probabilities if low <= p <= 1.0)
        else:
            count = sum(1 for p in probabilities if low <= p < high)
        probability_distribution.append({"bucket": f"{low:.1f}-{high:.1f}", "count": count})

    return {
        "summary": summary,
        "risk_distribution": risk_distribution,
        "trend": trend,
        "by_transaction_type": by_transaction_type,
        "probability_distribution": probability_distribution,
    }

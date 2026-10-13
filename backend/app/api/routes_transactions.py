"""
GET /transactions (paginated, filterable) and GET /transactions/{transaction_id}.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE
from app.database import get_db
from app.models.db_models import TransactionRecord
from app.schemas.transaction import PaginatedTransactions, TransactionDetailOut

router = APIRouter(tags=["transactions"])
logger = logging.getLogger("fraud_api.routes.transactions")


@router.get("/transactions", response_model=PaginatedTransactions)
def list_transactions(
    db: Session = Depends(get_db),
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    risk_level: Optional[str] = Query(None, description="Filter: LOW | MEDIUM | HIGH"),
    prediction: Optional[str] = Query(None, description="Filter: legitimate | suspicious | fraudulent"),
    transaction_type: Optional[str] = None,
    search: Optional[str] = Query(None, description="Matches transaction_id or location"),
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
):
    query = db.query(TransactionRecord)

    if risk_level:
        query = query.filter(TransactionRecord.risk_level == risk_level.upper())
    if prediction:
        query = query.filter(TransactionRecord.prediction == prediction.lower())
    if transaction_type:
        query = query.filter(TransactionRecord.transaction_type == transaction_type.upper())
    if date_from:
        query = query.filter(TransactionRecord.created_at >= date_from)
    if date_to:
        query = query.filter(TransactionRecord.created_at <= date_to)
    if search:
        like = f"%{search}%"
        query = query.filter(
            (TransactionRecord.transaction_id.ilike(like)) | (TransactionRecord.location.ilike(like))
        )

    total = query.count()
    items = (
        query.order_by(TransactionRecord.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return {"total": total, "page": page, "page_size": page_size, "items": items}


@router.get("/transactions/{transaction_id}", response_model=TransactionDetailOut)
def get_transaction(transaction_id: str, db: Session = Depends(get_db)):
    record = (
        db.query(TransactionRecord)
        .filter(TransactionRecord.transaction_id == transaction_id)
        .first()
    )
    if record is None:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")
    return record

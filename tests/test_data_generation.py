"""
Tests for ml/src/generate_synthetic_data.py.

Run (from repo root, with ml/requirements.txt installed):
    pytest tests/test_data_generation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from src.config import ALL_FEATURES, TARGET  # noqa: E402
from src.generate_synthetic_data import generate  # noqa: E402


def test_has_expected_shape_and_columns(synthetic_df):
    assert len(synthetic_df) == 2000
    for col in ALL_FEATURES + [TARGET, "transaction_id", "customer_id", "timestamp"]:
        assert col in synthetic_df.columns, f"missing column: {col}"


def test_target_is_binary(synthetic_df):
    assert set(synthetic_df[TARGET].unique()) <= {0, 1}


def test_fraud_rate_is_realistically_imbalanced(synthetic_df):
    fraud_rate = synthetic_df[TARGET].mean()
    assert 0.001 < fraud_rate < 0.10


def test_amounts_are_positive(synthetic_df):
    assert (synthetic_df["amount"] > 0).all()
    assert (synthetic_df["customer_avg_amount_30d"] > 0).all()


def test_transaction_ids_are_unique(synthetic_df):
    assert synthetic_df["transaction_id"].is_unique


def test_same_seed_is_reproducible():
    a = generate(n_rows=500, seed=42)
    b = generate(n_rows=500, seed=42)
    assert a.equals(b)


def test_different_seed_gives_different_data():
    a = generate(n_rows=500, seed=1)
    b = generate(n_rows=500, seed=2)
    assert not a["amount"].equals(b["amount"])


def test_risky_transaction_types_show_higher_fraud_rate():
    df = generate(n_rows=20000, seed=7)
    rates = df.groupby("transaction_type")[TARGET].mean()
    risky = rates[["TRANSFER", "CASH_OUT"]].mean()
    other = rates.drop(["TRANSFER", "CASH_OUT"]).mean()
    assert risky > other

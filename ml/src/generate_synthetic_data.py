"""
Generates a synthetic but realistic financial-transactions dataset with a
known, learnable fraud pattern.

Why synthetic: this pipeline is designed to run against a real labeled
dataset (e.g. a Kaggle credit-card-fraud or PaySim-style export) — just
drop a CSV with matching columns at data/raw/transactions.csv, or point
DATA_RAW_PATH at it. No such dataset is bundled here, so this script
creates one with the same shape.

The fraud rate is intentionally low (~2%) to mirror real-world class
imbalance. Fraud likelihood is driven by a mix of transaction and
behavioral features (amount relative to the customer's typical spend,
transaction type, foreign-transaction flag, velocity, account age, time
of day) so downstream models have real signal to learn from and
explainability output (SHAP / feature importance) is meaningful rather
than arbitrary.

Run:
    cd ml && python -m src.generate_synthetic_data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # -> ml/

import numpy as np
import pandas as pd

from src.config import DATA_RAW_PATH, RANDOM_SEED

N_ROWS = 60_000

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
TRANSACTION_TYPE_WEIGHTS = [0.40, 0.15, 0.15, 0.10, 0.20]

MERCHANT_CATEGORIES = ["grocery", "electronics", "travel", "entertainment", "utilities", "dining", "other"]

LOCATIONS = [
    "New York", "Los Angeles", "Chicago", "Houston", "Delhi", "Mumbai",
    "London", "Toronto", "Singapore", "Sydney", "Dubai", "Lagos",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_rows: int = N_ROWS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_ids = rng.integers(1000, 9000, size=n_rows)
    transaction_ids = [f"TXN{100000 + i}" for i in range(n_rows)]

    start = pd.Timestamp("2026-06-01")
    minutes_offset = rng.integers(0, 90 * 24 * 60, size=n_rows)
    timestamps = start + pd.to_timedelta(minutes_offset, unit="m")
    hour_of_day = timestamps.hour.to_numpy()

    transaction_type = rng.choice(TRANSACTION_TYPES, size=n_rows, p=TRANSACTION_TYPE_WEIGHTS)
    merchant_category = rng.choice(MERCHANT_CATEGORIES, size=n_rows)
    location = rng.choice(LOCATIONS, size=n_rows)

    account_age_days = rng.integers(1, 3650, size=n_rows)
    customer_avg_amount_30d = np.round(rng.lognormal(mean=4.0, sigma=0.6, size=n_rows), 2)
    amount = np.round(rng.lognormal(mean=4.0, sigma=1.0, size=n_rows), 2)
    num_transactions_last_24h = rng.poisson(lam=2.0, size=n_rows)
    is_foreign_transaction = rng.binomial(1, 0.08, size=n_rows)

    # --- Fraud likelihood model ------------------------------------------
    amount_ratio = amount / np.maximum(customer_avg_amount_30d, 1.0)
    risky_type = np.isin(transaction_type, ["TRANSFER", "CASH_OUT"]).astype(float)
    odd_hour = ((hour_of_day >= 0) & (hour_of_day <= 5)).astype(float)
    new_account = (account_age_days < 30).astype(float)
    high_velocity = (num_transactions_last_24h >= 6).astype(float)

    logit = (
        -6.2
        + 1.1 * np.log1p(amount_ratio)
        + 1.9 * risky_type
        + 1.4 * is_foreign_transaction
        + 0.9 * odd_hour
        + 1.0 * new_account
        + 1.1 * high_velocity
        + rng.normal(0, 0.6, size=n_rows)
    )
    fraud_prob = _sigmoid(logit)
    is_fraud = rng.binomial(1, fraud_prob)

    df = pd.DataFrame({
        "transaction_id": transaction_ids,
        "customer_id": [f"CUST{c}" for c in customer_ids],
        "timestamp": timestamps,
        "amount": amount,
        "transaction_type": transaction_type,
        "merchant_category": merchant_category,
        "location": location,
        "is_foreign_transaction": is_foreign_transaction,
        "account_age_days": account_age_days,
        "customer_avg_amount_30d": customer_avg_amount_30d,
        "num_transactions_last_24h": num_transactions_last_24h,
        "hour_of_day": hour_of_day,
        "is_fraud": is_fraud,
    })
    return df


def main() -> None:
    df = generate()
    DATA_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_RAW_PATH, index=False)
    fraud_rate = df["is_fraud"].mean()
    print(f"Wrote {len(df):,} rows to {DATA_RAW_PATH}")
    print(f"Fraud rate: {fraud_rate:.2%} ({df['is_fraud'].sum():,} fraudulent / {len(df):,} total)")
    print(f"\nColumn dtypes:\n{df.dtypes}")


if __name__ == "__main__":
    main()

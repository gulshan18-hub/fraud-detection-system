# data/

Raw and processed data files are git-ignored (see the root `.gitignore`) —
only this README and `.gitkeep` placeholders are committed.

## raw/transactions.csv

The dataset the pipeline trains on. Generate a realistic synthetic dataset
with a known, learnable fraud pattern:

```bash
cd ml
python -m src.generate_synthetic_data
```

This is a stand-in because no real labeled fraud dataset is bundled with
the repo. To use a real one instead (e.g. a Kaggle credit-card-fraud or
PaySim-style export), either:

1. Drop a CSV with matching columns at `data/raw/transactions.csv`, or
2. Point the loader at it via the `DATA_RAW_PATH` environment variable.

Required columns are defined in one place, `ml/src/config.py`:

- Numeric: `amount`, `account_age_days`, `customer_avg_amount_30d`,
  `num_transactions_last_24h`, `hour_of_day`, `is_foreign_transaction`
- Categorical: `transaction_type`, `merchant_category`, `location`
- Target: `is_fraud` (0/1)

If your real dataset has different column names or fewer features, update
`NUMERIC_FEATURES` / `CATEGORICAL_FEATURES` in `ml/src/config.py` — every
other file (preprocessing, training, and later the backend) reads the
feature list from there rather than hardcoding it.

## processed/

Reserved for cached intermediate datasets. Currently unused — the pipeline
preprocesses in-memory via the versioned sklearn pipeline in
`ml/src/preprocessing.py`, so there's nothing to precompute yet.

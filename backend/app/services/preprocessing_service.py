"""
Turns a raw request (which, per the API spec, may supply only amount,
transaction_type, and location) into the fully-resolved feature row the
model needs, filling in neutral defaults for context a single-transaction
form can't reasonably know (e.g. the account's trailing-24h transaction
count). Any caller that DOES have real values -- notably batch CSV
uploads with richer columns -- should just supply them; explicit values
always win over defaults, including an explicit 0 or False.

This is also the single place values get validated for BOTH the JSON
/predict path and the CSV /predict/batch path, so the two can never
disagree about what counts as a valid transaction. (The JSON path
additionally gets Pydantic's checks at the HTTP boundary; the CSV path
has no such layer, which is exactly why the same rules live here too.)
Error messages name the offending field, since in a batch upload they're
shown back to the person as "Row 7: ...".

Pure pandas/stdlib on purpose: no FastAPI/Pydantic dependency, so this is
directly unit-testable.
"""
from __future__ import annotations

import io
import math
from datetime import datetime, timezone

import pandas as pd

REQUIRED_CSV_COLUMNS = {"amount", "transaction_type", "location"}

_TRUE_STRINGS = {"true", "t", "yes", "y", "1"}
_FALSE_STRINGS = {"false", "f", "no", "n", "0"}

# Used only if the loaded model's metadata predates default_feature_values
# (defensive fallback -- normal operation always passes real ones in).
_FALLBACK_DEFAULTS = {
    "merchant_category": "other",
    "is_foreign_transaction": 0,
    "account_age_days": 365,
    "customer_avg_amount_30d": 100.0,
    "num_transactions_last_24h": 1,
}


def _is_missing(value) -> bool:
    """True for None, and for NaN (pandas' representation of a blank cell
    in an optional CSV column) -- `value is None` alone misses the NaN
    case, which is common enough in real batch uploads to be worth
    handling explicitly rather than letting `int(nan)` blow up later."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _coalesce(raw: dict, key: str, default):
    """Like dict.get(key, default), but also falls through on an explicit
    None/NaN, while still preserving explicit falsy-but-meaningful values
    like 0 or False."""
    value = raw.get(key)
    return default if _is_missing(value) else value


def _as_float(field: str, value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"`{field}` must be a number, got {value!r}.") from None


def _as_int(field: str, value) -> int:
    """Accepts integral floats too (a CSV column with blanks is read by
    pandas as float, so 900 arrives as 900.0), but rejects 3.7."""
    try:
        as_float = float(value)
        if not math.isfinite(as_float) or as_float != int(as_float):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"`{field}` must be a whole number, got {value!r}.") from None
    return int(as_float)


def _as_bool(field: str, value) -> bool:
    """Deliberately NOT plain bool(): bool("false") is True in Python, which
    would silently turn a CSV cell reading "false"/"no" into a foreign
    transaction."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
        raise ValueError(f"`{field}` must be true/false (or yes/no, 1/0), got {value!r}.")
    try:
        return bool(int(value))
    except (TypeError, ValueError):
        raise ValueError(f"`{field}` must be true/false (or yes/no, 1/0), got {value!r}.") from None


def build_feature_row(raw: dict, defaults: dict | None = None) -> dict:
    """`defaults` should be the trained model's `default_feature_values`
    (see ml/src/train.py) -- population-typical values computed from the
    training data. Deliberately NOT derived from the current transaction's
    own amount: assuming an unknown customer's typical spend equals
    today's transaction would silently hide the exact large-one-off-amount
    signal a fraud model needs to catch, and would also make the default
    itself look like a fabricated outlier to any explanation built on top
    of it. Explicit values in `raw` always win over defaults."""
    defaults = defaults or {}

    if _is_missing(raw.get("amount")):
        raise ValueError("`amount` is required.")
    if _is_missing(raw.get("transaction_type")) or not str(raw.get("transaction_type")).strip():
        raise ValueError("`transaction_type` is required.")
    if _is_missing(raw.get("location")) or not str(raw.get("location")).strip():
        raise ValueError("`location` is required.")

    def default_for(key: str):
        return defaults.get(key, _FALLBACK_DEFAULTS[key])

    amount = _as_float("amount", raw["amount"])
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError(f"`amount` must be a positive number, got {raw['amount']!r}.")

    hour_of_day = _as_int("hour_of_day", _coalesce(raw, "hour_of_day", datetime.now(timezone.utc).hour))
    if not 0 <= hour_of_day <= 23:
        raise ValueError(f"`hour_of_day` must be between 0 and 23, got {hour_of_day}.")

    account_age_days = _as_int("account_age_days", _coalesce(raw, "account_age_days", default_for("account_age_days")))
    customer_avg_amount_30d = _as_float(
        "customer_avg_amount_30d", _coalesce(raw, "customer_avg_amount_30d", default_for("customer_avg_amount_30d"))
    )
    num_transactions_last_24h = _as_int(
        "num_transactions_last_24h",
        _coalesce(raw, "num_transactions_last_24h", default_for("num_transactions_last_24h")),
    )
    for field, value in (
        ("account_age_days", account_age_days),
        ("customer_avg_amount_30d", customer_avg_amount_30d),
        ("num_transactions_last_24h", num_transactions_last_24h),
    ):
        if value < 0:
            raise ValueError(f"`{field}` cannot be negative, got {value}.")

    return {
        "amount": amount,
        "transaction_type": str(raw["transaction_type"]).strip().upper(),
        "location": str(raw["location"]).strip(),
        "merchant_category": str(_coalesce(raw, "merchant_category", default_for("merchant_category"))).strip().lower(),
        "is_foreign_transaction": int(
            _as_bool("is_foreign_transaction", _coalesce(raw, "is_foreign_transaction", default_for("is_foreign_transaction")))
        ),
        "account_age_days": account_age_days,
        "customer_avg_amount_30d": customer_avg_amount_30d,
        "num_transactions_last_24h": num_transactions_last_24h,
        "hour_of_day": hour_of_day,
    }


def parse_batch_csv(csv_bytes: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse file as CSV: {exc}") from exc

    if df.empty:
        raise ValueError("CSV has no data rows.")

    missing = REQUIRED_CSV_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {sorted(missing)}. "
            f"Required: {sorted(REQUIRED_CSV_COLUMNS)}."
        )
    return df

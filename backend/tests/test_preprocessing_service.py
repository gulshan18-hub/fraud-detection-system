"""
Tests for app/services/preprocessing_service.py.

Run (from backend/, with requirements.txt installed):
    pytest tests/test_preprocessing_service.py
"""
from __future__ import annotations

import math

import pytest

from app.services.preprocessing_service import build_feature_row, parse_batch_csv


def test_minimal_input_fills_defaults():
    row = build_feature_row({"amount": 2500, "transaction_type": "transfer", "location": "Delhi"})
    assert row["amount"] == 2500.0
    assert row["transaction_type"] == "TRANSFER"  # normalized to uppercase
    assert row["location"] == "Delhi"
    # defaults should be population-typical, not derived from `amount`
    # itself -- this is the exact bug this project caught and fixed.
    assert row["customer_avg_amount_30d"] != row["amount"]
    assert 0 <= row["hour_of_day"] <= 23


def test_explicit_values_override_defaults():
    row = build_feature_row({
        "amount": 100,
        "transaction_type": "PAYMENT",
        "location": "Boston",
        "account_age_days": 5,
        "is_foreign_transaction": True,
    })
    assert row["account_age_days"] == 5
    assert row["is_foreign_transaction"] == 1


def test_explicit_falsy_values_are_preserved_not_defaulted():
    row = build_feature_row({
        "amount": 50,
        "transaction_type": "PAYMENT",
        "location": "Reno",
        "num_transactions_last_24h": 0,
        "is_foreign_transaction": False,
    })
    assert row["num_transactions_last_24h"] == 0
    assert row["is_foreign_transaction"] == 0


@pytest.mark.parametrize("missing_field", ["amount", "transaction_type", "location"])
def test_missing_required_field_raises(missing_field):
    payload = {"amount": 10, "transaction_type": "PAYMENT", "location": "NYC"}
    del payload[missing_field]
    with pytest.raises(ValueError):
        build_feature_row(payload)


def test_defaults_dict_is_used_when_provided():
    defaults = {"account_age_days": 999, "customer_avg_amount_30d": 42.0}
    row = build_feature_row({"amount": 10, "transaction_type": "PAYMENT", "location": "NYC"}, defaults=defaults)
    assert row["account_age_days"] == 999
    assert row["customer_avg_amount_30d"] == 42.0


def test_nan_in_optional_field_falls_back_to_default():
    row = build_feature_row({
        "amount": 10,
        "transaction_type": "PAYMENT",
        "location": "NYC",
        "account_age_days": float("nan"),
    })
    assert not math.isnan(row["account_age_days"])


def test_parse_batch_csv_happy_path():
    csv_bytes = b"amount,transaction_type,location\n100,PAYMENT,NYC\n200,TRANSFER,LA\n"
    df = parse_batch_csv(csv_bytes)
    assert len(df) == 2
    assert list(df.columns) == ["amount", "transaction_type", "location"]


def test_parse_batch_csv_rejects_missing_columns():
    csv_bytes = b"amount,location\n100,NYC\n"
    with pytest.raises(ValueError):
        parse_batch_csv(csv_bytes)


def test_parse_batch_csv_rejects_empty_file():
    with pytest.raises(ValueError):
        parse_batch_csv(b"amount,transaction_type,location\n")


def _valid(**overrides):
    return {"amount": 100, "transaction_type": "PAYMENT", "location": "NYC", **overrides}


@pytest.mark.parametrize("bad_amount", [0, -5, float("inf"), "abc"])
def test_invalid_amount_is_rejected_with_field_name_in_message(bad_amount):
    with pytest.raises(ValueError) as exc_info:
        build_feature_row(_valid(amount=bad_amount))
    assert "amount" in str(exc_info.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("hour_of_day", 99),
        ("hour_of_day", -1),
        ("account_age_days", -3),
        ("num_transactions_last_24h", -1),
        ("customer_avg_amount_30d", -10.0),
    ],
)
def test_out_of_range_optional_fields_are_rejected(field, value):
    with pytest.raises(ValueError) as exc_info:
        build_feature_row(_valid(**{field: value}))
    assert field in str(exc_info.value)


def test_non_integer_value_for_whole_number_field_is_rejected():
    with pytest.raises(ValueError) as exc_info:
        build_feature_row(_valid(account_age_days=3.7))
    assert "account_age_days" in str(exc_info.value)


def test_integral_float_is_accepted_for_whole_number_field():
    row = build_feature_row(_valid(account_age_days=900.0))
    assert row["account_age_days"] == 900


@pytest.mark.parametrize(
    "raw_value,expected",
    [(True, 1), (False, 0), (1, 1), (0, 0), ("true", 1), ("False", 0), ("yes", 1), ("NO", 0), ("1", 1), ("0", 0)],
)
def test_foreign_flag_parses_common_boolean_spellings(raw_value, expected):
    row = build_feature_row(_valid(is_foreign_transaction=raw_value))
    assert row["is_foreign_transaction"] == expected


def test_string_false_is_not_treated_as_truthy():
    assert build_feature_row(_valid(is_foreign_transaction="false"))["is_foreign_transaction"] == 0


def test_unrecognized_boolean_string_is_rejected():
    with pytest.raises(ValueError) as exc_info:
        build_feature_row(_valid(is_foreign_transaction="maybe"))
    assert "is_foreign_transaction" in str(exc_info.value)

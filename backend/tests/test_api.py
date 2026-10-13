"""
HTTP-level tests for the FastAPI app, via TestClient (no real server, no
real network -- requests go directly through the ASGI app in-process) and
a disposable test database (see conftest.py's `client` fixture).

Run (from backend/, with requirements.txt installed and a trained model):
    pytest tests/test_api.py

NOTE ON VERIFICATION: fastapi/httpx/sqlalchemy aren't installable in the
sandbox this project was built in, so this file could not be executed
there (unlike most of the test suite, which was run for real -- see the
root README). Written carefully against the same patterns used
throughout, but please run this file yourself to confirm.
"""
from __future__ import annotations


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_minimal_payload_matches_spec_example(client):
    response = client.post(
        "/predict",
        json={"amount": 2500, "transaction_type": "TRANSFER", "location": "Delhi"},
    )
    assert response.status_code == 200
    body = response.json()
    for key in ("prediction", "fraud_probability", "risk_level", "transaction_id"):
        assert key in body
    assert body["prediction"] in ("legitimate", "suspicious", "fraudulent")
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_predict_missing_amount_is_422(client):
    response = client.post("/predict", json={"transaction_type": "PAYMENT", "location": "NYC"})
    assert response.status_code == 422


def test_predict_negative_amount_is_rejected(client):
    # Caught by Pydantic's Field(gt=0) at the HTTP boundary -- a different
    # code path than the batch CSV route's build_feature_row validation,
    # which is exactly why both need their own test coverage.
    response = client.post("/predict", json={"amount": -5, "transaction_type": "PAYMENT", "location": "NYC"})
    assert response.status_code == 422


def test_predict_unknown_transaction_type_is_422(client):
    response = client.post("/predict", json={"amount": 100, "transaction_type": "NOT_REAL", "location": "NYC"})
    assert response.status_code == 422


def test_predict_persists_to_database_and_is_retrievable(client):
    created = client.post(
        "/predict", json={"amount": 300, "transaction_type": "PAYMENT", "location": "Boston"}
    ).json()

    fetched = client.get(f"/transactions/{created['transaction_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["transaction_id"] == created["transaction_id"]
    assert fetched.json()["amount"] == 300


def test_get_nonexistent_transaction_is_404(client):
    response = client.get("/transactions/TXN-DOES-NOT-EXIST")
    assert response.status_code == 404


def test_transactions_list_is_paginated(client):
    for i in range(5):
        client.post("/predict", json={"amount": 10 + i, "transaction_type": "PAYMENT", "location": "NYC"})

    response = client.get("/transactions", params={"page": 1, "page_size": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["page"] == 1
    assert body["page_size"] == 2
    assert len(body["items"]) == 2
    assert body["total"] >= 5


def test_transactions_filter_by_risk_level(client):
    client.post("/predict", json={"amount": 20, "transaction_type": "PAYMENT", "location": "NYC"})
    response = client.get("/transactions", params={"risk_level": "LOW"})
    assert response.status_code == 200
    assert all(item["risk_level"] == "LOW" for item in response.json()["items"])


def test_batch_predict_happy_path(client):
    csv_content = b"amount,transaction_type,location\n100,PAYMENT,NYC\n5000,TRANSFER,Dubai\n"
    response = client.post(
        "/predict/batch",
        files={"file": ("transactions.csv", csv_content, "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_transactions"] == 2
    assert len(body["results"]) == 2
    assert body["fraudulent_count"] + body["suspicious_count"] + body["legitimate_count"] == 2


def test_batch_predict_reports_skipped_rows_without_failing(client):
    csv_content = (
        b"amount,transaction_type,location\n"
        b"100,PAYMENT,NYC\n"
        b"-5,PAYMENT,NYC\n"          # invalid amount
        b"200,NOT_A_TYPE,NYC\n"      # unknown type
    )
    response = client.post(
        "/predict/batch",
        files={"file": ("transactions.csv", csv_content, "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_transactions"] == 1
    assert body["skipped_count"] == 2
    assert len(body["skipped_examples"]) == 2


def test_batch_predict_rejects_non_csv_extension(client):
    response = client.post(
        "/predict/batch",
        files={"file": ("transactions.txt", b"not a csv", "text/plain")},
    )
    assert response.status_code == 400


def test_batch_predict_rejects_missing_required_columns(client):
    response = client.post(
        "/predict/batch",
        files={"file": ("transactions.csv", b"amount,location\n100,NYC\n", "text/csv")},
    )
    assert response.status_code == 422


def test_model_info_returns_metrics_and_thresholds(client):
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"]
    assert "precision" in body["test_metrics"] or "pr_auc" in body["test_metrics"]
    assert set(body["risk_thresholds"].keys()) >= {"low_max", "high_min"}


def test_analytics_returns_all_sections(client):
    client.post("/predict", json={"amount": 50, "transaction_type": "PAYMENT", "location": "NYC"})
    response = client.get("/analytics")
    assert response.status_code == 200
    body = response.json()
    for key in ("summary", "risk_distribution", "trend", "by_transaction_type", "probability_distribution"):
        assert key in body
    assert body["summary"]["total_transactions"] >= 1


def test_cors_header_present_for_configured_origin(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_internal_errors_never_leak_a_stack_trace(client):
    # app.state.model is looked up fresh on every request (unlike a route
    # function, which FastAPI binds once at decoration time and can't be
    # swapped out afterward) -- so replacing it with something that blows
    # up on access genuinely exercises a real request-time failure.
    from app.main import app

    class BrokenModel:
        @property
        def metadata(self):
            raise RuntimeError("deliberately broken for this test")

    original_model = app.state.model
    app.state.model = BrokenModel()
    try:
        response = client.get("/model/info")
    finally:
        app.state.model = original_model

    assert response.status_code == 500
    assert "Traceback" not in response.text
    assert "RuntimeError" not in response.text

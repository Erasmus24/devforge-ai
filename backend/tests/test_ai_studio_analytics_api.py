import csv
import pytest
from datetime import date
from fastapi.testclient import TestClient

from app.main import app
from app.api import ai_studio_analytics as analytics_api


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_usage_summary_returns_metrics(client, monkeypatch):
    expected = {
        "total_generations": 5,
        "successful_generations": 4,
        "failed_generations": 1,
        "fallback_attempted_generations": 2,
        "fallback_recovered_generations": 1,
        "total_attempts": 7,
        "successful_attempts": 5,
        "failed_attempts": 1,
        "timeout_attempts": 1,
        "input_tokens": 1200,
        "output_tokens": 800,
        "total_tokens": 2000,
        "average_duration_ms": 1250.5,
        "estimated_cost_usd": None,
        "priced_attempts": 0,
    }
    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "get_usage_summary",
        lambda: expected,
    )

    response = client.get("/api/ai-studio/analytics/summary")

    assert response.status_code == 200
    assert response.json() == expected


def test_usage_summary_allows_unknown_metrics(client, monkeypatch):
    expected = {
        "total_generations": 0,
        "successful_generations": 0,
        "failed_generations": 0,
        "fallback_attempted_generations": 0,
        "fallback_recovered_generations": 0,
        "total_attempts": 0,
        "successful_attempts": 0,
        "failed_attempts": 0,
        "timeout_attempts": 0,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "average_duration_ms": None,
        "estimated_cost_usd": None,
        "priced_attempts": 0,
    }
    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "get_usage_summary",
        lambda: expected,
    )

    response = client.get("/api/ai-studio/analytics/summary")

    assert response.status_code == 200
    assert response.json() == expected


def test_model_usage_returns_grouped_metrics(client, monkeypatch):
    expected = [{
        "model_id": "gemini-test-model",
        "provider": "Gemini",
        "total_attempts": 3,
        "total_generations": 2,
        "successful_attempts": 2,
        "failed_attempts": 1,
        "timeout_attempts": 0,
        "input_tokens": 500,
        "output_tokens": 300,
        "total_tokens": 800,
        "average_duration_ms": 900.0,
        "estimated_cost_usd": None,
        "priced_attempts": 0,
    }]
    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "get_usage_by_model",
        lambda: expected,
    )

    response = client.get("/api/ai-studio/analytics/models")

    assert response.status_code == 200
    assert response.json() == expected


def test_daily_usage_returns_daily_metrics(client, monkeypatch):
    expected = [{
        "usage_date": "2026-12-23",
        "total_attempts": 4,
        "total_generations": 3,
        "successful_attempts": 3,
        "failed_attempts": 1,
        "timeout_attempts": 0,
        "input_tokens": 900,
        "output_tokens": 450,
        "total_tokens": 1350,
        "estimated_cost_usd": None,
        "priced_attempts": 0,
    }]
    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "get_daily_usage",
        lambda: expected,
    )

    response = client.get("/api/ai-studio/analytics/daily")

    assert response.status_code == 200
    assert response.json() == expected


@pytest.mark.parametrize(
    ("method", "endpoint", "detail"),
    [
        ("get_usage_summary", "/api/ai-studio/analytics/summary",
         "Unable to retrieve AI Studio usage summary."),
        ("get_usage_by_model", "/api/ai-studio/analytics/models",
         "Unable to retrieve AI Studio model usage."),
        ("get_daily_usage", "/api/ai-studio/analytics/daily",
         "Unable to retrieve AI Studio daily usage."),
    ],
)
def test_analytics_returns_500_when_store_fails(
    client, monkeypatch, method, endpoint, detail
):
    def raise_error():
        raise RuntimeError("Database failure")

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        method,
        raise_error,
    )

    response = client.get(endpoint)

    assert response.status_code == 500
    assert response.json()["detail"] == detail
def test_usage_history_returns_paginated_attempts(client, monkeypatch):
    expected = {
        "attempts": [{
            "id": 1,
            "generation_id": "generation-001",
            "conversation_id": "conversation-001",
            "model_id": "gemini-test-model",
            "provider": "Gemini",
            "strategy": "automatic_fallback",
            "attempt_number": 1,
            "status": "success",
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "duration_ms": 850,
            "estimated_cost_usd": None,
            "error_category": None,
            "created_at": "2026-12-23T10:00:00+00:00",
        }],
        "total": 12,
        "limit": 10,
        "offset": 0,
    }

    received = {}

    def mock_list_model_attempts(limit, offset):
        received["limit"] = limit
        received["offset"] = offset
        return expected

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_model_attempts",
        mock_list_model_attempts,
    )

    response = client.get(
        "/api/ai-studio/analytics/history?limit=10&offset=0"
    )

    assert response.status_code == 200
    assert response.json() == expected
    assert received == {"limit": 10, "offset": 0}

def test_usage_history_rejects_invalid_pagination(client):
    invalid_queries = [
        "?limit=0",
        "?limit=501",
        "?offset=-1",
    ]

    for query in invalid_queries:
        response = client.get(
            "/api/ai-studio/analytics/history" + query
        )
        assert response.status_code == 422

def test_usage_history_returns_500_when_store_fails(client, monkeypatch):
    def raise_error(limit, offset):
        raise RuntimeError("Database failure")

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_model_attempts",
        raise_error,
    )

    response = client.get("/api/ai-studio/analytics/history")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve AI Studio usage history."
    )


@pytest.mark.parametrize(
    ("endpoint", "method", "expected_response", "expected_arguments"),
    [
        (
            "/api/ai-studio/analytics/summary",
            "get_usage_summary",
            {
                "total_generations": 0,
        "successful_generations": 0,
        "failed_generations": 0,
        "fallback_attempted_generations": 0,
        "fallback_recovered_generations": 0,
                "total_attempts": 0,
                "successful_attempts": 0,
                "failed_attempts": 0,
                "timeout_attempts": 0,
                "priced_attempts": 0,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "average_duration_ms": None,
                "estimated_cost_usd": None,
            },
            {
                "start_date": date(2026, 12, 20),
                "end_date": date(2026, 12, 25),
            },
        ),
        (
            "/api/ai-studio/analytics/models",
            "get_usage_by_model",
            [],
            {
                "start_date": date(2026, 12, 20),
                "end_date": date(2026, 12, 25),
            },
        ),
        (
            "/api/ai-studio/analytics/daily",
            "get_daily_usage",
            [],
            {
                "start_date": date(2026, 12, 20),
                "end_date": date(2026, 12, 25),
            },
        ),
        (
            "/api/ai-studio/analytics/history",
            "list_model_attempts",
            {
                "attempts": [],
                "total": 0,
                "limit": 10,
                "offset": 5,
            },
            {
                "limit": 10,
                "offset": 5,
                "start_date": date(2026, 12, 20),
                "end_date": date(2026, 12, 25),
            },
        ),
    ],
)
def test_analytics_endpoints_pass_date_filters_to_store(
    client,
    monkeypatch,
    endpoint,
    method,
    expected_response,
    expected_arguments,
):
    received = {}

    def mock_store(**kwargs):
        received.update(kwargs)
        return expected_response

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        method,
        mock_store,
    )

    query = "?start_date=2026-12-20&end_date=2026-12-25"

    if method == "list_model_attempts":
        query += "&limit=10&offset=5"

    response = client.get(endpoint + query)

    assert response.status_code == 200
    assert response.json() == expected_response
    assert received == expected_arguments


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/ai-studio/analytics/summary",
        "/api/ai-studio/analytics/models",
        "/api/ai-studio/analytics/daily",
        "/api/ai-studio/analytics/history",
    ],
)
def test_analytics_endpoints_reject_malformed_dates(client, endpoint):
    response = client.get(endpoint + "?start_date=not-a-date")

    assert response.status_code == 422


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/ai-studio/analytics/summary",
        "/api/ai-studio/analytics/models",
        "/api/ai-studio/analytics/daily",
        "/api/ai-studio/analytics/history",
    ],
)
def test_analytics_endpoints_reject_reversed_date_ranges(client, endpoint):
    response = client.get(
        endpoint + "?start_date=2026-12-25&end_date=2026-12-20"
    )

    assert response.status_code == 422


def test_csv_export_returns_all_attempts(client, monkeypatch):
    expected = [
        {
            "id": "attempt-success",
            "created_at": "2026-12-25T10:00:00+00:00",
            "generation_id": "generation-1",
            "conversation_id": "conversation-1",
            "model_id": "gemini-3.8-flash",
            "provider": "Gemini",
            "strategy": "primary",
            "attempt_number": 1,
            "status": "success",
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "duration_ms": 1200.5,
            "estimated_cost_usd": None,
            "error_category": None,
        },
        {
            "id": "attempt-timeout",
            "created_at": "2026-12-25T10:00:05+00:00",
            "generation_id": "generation-1",
            "conversation_id": "conversation-1",
            "model_id": "gemini-3.5-flash-lite",
            "provider": "Gemini",
            "strategy": "fallback",
            "attempt_number": 2,
            "status": "timeout",
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "duration_ms": 20000,
            "estimated_cost_usd": None,
            "error_category": "timeout",
        },
    ]

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_all_model_attempts",
        lambda **kwargs: expected,
    )

    response = client.get("/api/ai-studio/analytics/export.csv")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment;" in response.headers["content-disposition"]
    assert "devforge-ai-studio-usage.csv" in response.headers["content-disposition"]

    rows = list(csv.DictReader(response.text.splitlines()))

    assert len(rows) == 2
    assert rows[0]["id"] == "attempt-success"
    assert rows[0]["status"] == "success"
    assert rows[0]["total_tokens"] == "150"
    assert rows[1]["id"] == "attempt-timeout"
    assert rows[1]["strategy"] == "fallback"
    assert rows[1]["status"] == "timeout"
    assert rows[1]["error_category"] == "timeout"


def test_csv_export_passes_date_filters_to_store(client, monkeypatch):
    received = {}

    def fake_export(**kwargs):
        received.update(kwargs)
        return []

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_all_model_attempts",
        fake_export,
    )

    response = client.get(
        "/api/ai-studio/analytics/export.csv"
        "?start_date=2026-12-20&end_date=2026-12-25"
    )

    assert response.status_code == 200
    assert received == {
        "start_date": date(2026, 12, 20),
        "end_date": date(2026, 12, 25),
    }


def test_csv_export_rejects_reversed_date_range(client, monkeypatch):
    def unexpected_export(**kwargs):
        pytest.fail("Store should not be called for a reversed date range.")

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_all_model_attempts",
        unexpected_export,
    )

    response = client.get(
        "/api/ai-studio/analytics/export.csv"
        "?start_date=2026-12-25&end_date=2026-12-20"
    )

    assert response.status_code == 422


def test_csv_export_returns_header_when_history_is_empty(client, monkeypatch):
    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_all_model_attempts",
        lambda **kwargs: [],
    )

    response = client.get("/api/ai-studio/analytics/export.csv")

    assert response.status_code == 200

    rows = list(csv.DictReader(response.text.splitlines()))
    assert rows == []

    headers = next(csv.reader(response.text.splitlines()))
    assert headers[0] == "id"
    assert "generation_id" in headers
    assert "status" in headers


def test_csv_export_is_not_limited_to_500_attempts(client, monkeypatch):
    attempts = [
        {
            "id": f"attempt-{index}",
            "created_at": "2026-12-25T10:00:00+00:00",
            "generation_id": f"generation-{index}",
            "conversation_id": None,
            "model_id": "gemini-3.8-flash",
            "provider": "Gemini",
            "strategy": "primary",
            "attempt_number": 1,
            "status": "success",
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "duration_ms": 100,
            "estimated_cost_usd": None,
            "error_category": None,
        }
        for index in range(505)
    ]

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        "list_all_model_attempts",
        lambda **kwargs: attempts,
    )

    response = client.get("/api/ai-studio/analytics/export.csv")

    assert response.status_code == 200

    rows = list(csv.DictReader(response.text.splitlines()))
    assert len(rows) == 505
    assert rows[0]["id"] == "attempt-0"
    assert rows[-1]["id"] == "attempt-504"

@pytest.mark.parametrize(
    ("endpoint", "store_method", "expected"),
    [
        (
            "providers",
            "get_provider_performance",
            [{
                "provider": "Gemini",
                "total_attempts": 3,
                "total_generations": 2,
                "successful_attempts": 2,
                "failed_attempts": 1,
                "timeout_attempts": 0,
                "success_rate_pct": 66.67,
                "average_duration_ms": 900.0,
                "input_tokens": 500,
                "output_tokens": 300,
                "total_tokens": 800,
                "estimated_cost_usd": None,
                "priced_attempts": 0,
            }],
        ),
        (
            "reliability",
            "get_model_reliability_trends",
            [{
                "usage_date": "2026-12-25",
                "model_id": "gemini-test-model",
                "provider": "Gemini",
                "total_attempts": 3,
                "total_generations": 2,
                "successful_attempts": 2,
                "failed_attempts": 1,
                "timeout_attempts": 0,
                "success_rate_pct": 66.67,
                "failure_rate_pct": 33.33,
            }],
        ),
        (
            "fallbacks",
            "get_fallback_trends",
            [{
                "usage_date": "2026-12-25",
                "total_generations": 3,
                "fallback_attempted_generations": 2,
                "fallback_recovered_generations": 1,
                "fallback_recovery_rate_pct": 50.0,
            }],
        ),
        (
            "latency",
            "get_latency_percentiles",
            {
                "overall": {
                    "sample_count": 10,
                    "p50_ms": 500.0,
                    "p95_ms": 1500.0,
                    "p99_ms": 1500.0,
                },
                "by_provider": [{
                    "provider": "Gemini",
                    "sample_count": 10,
                    "p50_ms": 500.0,
                    "p95_ms": 1500.0,
                    "p99_ms": 1500.0,
                }],
            },
        ),
    ],
)
def test_observability_endpoints_return_metrics(
    client, monkeypatch, endpoint, store_method, expected
):
    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        store_method,
        lambda **kwargs: expected,
    )

    response = client.get(f"/api/ai-studio/analytics/{endpoint}")

    assert response.status_code == 200
    assert response.json() == expected


@pytest.mark.parametrize(
    ("endpoint", "store_method"),
    [
        ("providers", "get_provider_performance"),
        ("reliability", "get_model_reliability_trends"),
        ("fallbacks", "get_fallback_trends"),
        ("latency", "get_latency_percentiles"),
    ],
)
def test_observability_endpoints_forward_date_filters(
    client, monkeypatch, endpoint, store_method
):
    received = {}

    def fake_store(**kwargs):
        received.update(kwargs)
        return {"overall": {"sample_count": 0}, "by_provider": []} if endpoint == "latency" else []

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        store_method,
        fake_store,
    )

    response = client.get(
        f"/api/ai-studio/analytics/{endpoint}"
        "?start_date=2026-12-20&end_date=2026-12-25"
    )

    assert response.status_code == 200
    assert received == {
        "start_date": date(2026, 12, 20),
        "end_date": date(2026, 12, 25),
    }


@pytest.mark.parametrize("endpoint", ["providers", "reliability", "fallbacks", "latency"])
def test_observability_endpoints_reject_reversed_date_ranges(
    client, monkeypatch, endpoint
):
    def unexpected_store(**kwargs):
        pytest.fail("Store should not be called for a reversed date range.")

    for store_method in (
        "get_provider_performance",
        "get_model_reliability_trends",
        "get_fallback_trends",
        "get_latency_percentiles",
    ):
        monkeypatch.setattr(
            analytics_api.usage_analytics_store,
            store_method,
            unexpected_store,
        )

    response = client.get(
        f"/api/ai-studio/analytics/{endpoint}"
        "?start_date=2026-12-25&end_date=2026-12-20"
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("endpoint", "store_method"),
    [
        ("providers", "get_provider_performance"),
        ("reliability", "get_model_reliability_trends"),
        ("fallbacks", "get_fallback_trends"),
        ("latency", "get_latency_percentiles"),
    ],
)
def test_observability_endpoints_return_500_when_store_fails(
    client, monkeypatch, endpoint, store_method
):
    def failing_store(**kwargs):
        raise RuntimeError("Simulated analytics store failure.")

    monkeypatch.setattr(
        analytics_api.usage_analytics_store,
        store_method,
        failing_store,
    )

    response = client.get(f"/api/ai-studio/analytics/{endpoint}")

    assert response.status_code == 500
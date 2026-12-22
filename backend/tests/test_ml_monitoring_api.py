import asyncio

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

BASE_URL = "/api/ai/model-studio/monitoring"


def test_monitoring_metrics_endpoint_returns_200():
    response = client.get(f"{BASE_URL}/metrics")

    assert response.status_code == 200
    assert "metrics" in response.json()
    assert "total_requests" in response.json()["metrics"]


def test_monitoring_performance_endpoint_returns_200():
    response = client.get(f"{BASE_URL}/performance")

    assert response.status_code == 200
    assert "input_statistics" in response.json()
    assert "output_statistics" in response.json()


def test_monitoring_endpoints_reject_invalid_timestamps():
    for endpoint in ("metrics", "performance"):
        response = client.get(
            f"{BASE_URL}/{endpoint}",
            params={"start_time": "not-a-date"},
        )

        assert response.status_code == 422


def test_monitoring_endpoints_reject_timezone_naive_timestamps():
    for endpoint in ("metrics", "performance"):
        response = client.get(
            f"{BASE_URL}/{endpoint}",
            params={"start_time": "2026-12-21T12:00:00"},
        )

        assert response.status_code == 422


def test_monitoring_endpoints_reject_reversed_time_ranges():
    for endpoint in ("metrics", "performance"):
        response = client.get(
            f"{BASE_URL}/{endpoint}",
            params={
                "start_time": "2026-12-21T12:00:00Z",
                "end_time": "2026-12-20T12:00:00Z",
            },
        )

        assert response.status_code == 422


def test_monitoring_endpoints_accept_valid_time_ranges():
    for endpoint in ("metrics", "performance"):
        response = client.get(
            f"{BASE_URL}/{endpoint}",
            params={
                "start_time": "2026-12-20T12:00:00Z",
                "end_time": "2026-12-21T12:00:00Z",
            },
        )

        assert response.status_code == 200

def test_monitoring_drift_endpoint_returns_200(monkeypatch):
    from app.api import ml_monitoring

    expected = {
        "deployment_id": "test-deployment",
        "overall_drift_level": "LOW",
        "features": {},
    }

    def fake_detect_data_drift(**kwargs):
        assert kwargs["deployment_id"] == "test-deployment"
        assert kwargs["limit"] == 10000
        return expected

    monkeypatch.setattr(
        ml_monitoring.drift,
        "detect_data_drift",
        fake_detect_data_drift,
    )

    response = client.get(
        f"{BASE_URL}/drift",
        params={"deployment_id": "test-deployment"},
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_monitoring_drift_endpoint_accepts_filters(monkeypatch):
    from app.api import ml_monitoring

    captured = {}

    def fake_detect_data_drift(**kwargs):
        captured.update(kwargs)
        return {"overall_drift_level": "LOW"}

    monkeypatch.setattr(
        ml_monitoring.drift,
        "detect_data_drift",
        fake_detect_data_drift,
    )

    response = client.get(
        f"{BASE_URL}/drift",
        params={
            "deployment_id": "test-deployment",
            "start_time": "2026-12-20T12:00:00Z",
            "end_time": "2026-12-21T12:00:00Z",
            "limit": 500,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "deployment_id": "test-deployment",
        "start_time": "2026-12-20T12:00:00Z",
        "end_time": "2026-12-21T12:00:00Z",
        "limit": 500,
    }


def test_monitoring_drift_endpoint_requires_deployment_id():
    response = client.get(f"{BASE_URL}/drift")

    assert response.status_code == 422


def test_monitoring_drift_endpoint_rejects_invalid_limits():
    for limit in ("0", "-1", "10001"):
        response = client.get(
            f"{BASE_URL}/drift",
            params={
                "deployment_id": "test-deployment",
                "limit": limit,
            },
        )

        assert response.status_code == 422


def test_monitoring_drift_endpoint_rejects_invalid_timestamps():
    response = client.get(
        f"{BASE_URL}/drift",
        params={
            "deployment_id": "test-deployment",
            "start_time": "not-a-date",
        },
    )

    assert response.status_code == 422


def test_monitoring_drift_endpoint_rejects_timezone_naive_timestamps():
    response = client.get(
        f"{BASE_URL}/drift",
        params={
            "deployment_id": "test-deployment",
            "start_time": "2026-12-21T12:00:00",
        },
    )

    assert response.status_code == 422


def test_monitoring_drift_endpoint_rejects_reversed_time_ranges():
    response = client.get(
        f"{BASE_URL}/drift",
        params={
            "deployment_id": "test-deployment",
            "start_time": "2026-12-21T12:00:00Z",
            "end_time": "2026-12-20T12:00:00Z",
        },
    )

    assert response.status_code == 422


def test_monitoring_drift_endpoint_returns_422_for_service_validation(
    monkeypatch,
):
    from app.api import ml_monitoring

    def fake_detect_data_drift(**kwargs):
        raise ValueError("Drift baseline is unavailable.")

    monkeypatch.setattr(
        ml_monitoring.drift,
        "detect_data_drift",
        fake_detect_data_drift,
    )

    response = client.get(
        f"{BASE_URL}/drift",
        params={"deployment_id": "test-deployment"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Drift baseline is unavailable."


def test_monitoring_drift_endpoint_returns_500_for_unexpected_errors(
    monkeypatch,
):
    from app.api import ml_monitoring

    def fake_detect_data_drift(**kwargs):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(
        ml_monitoring.drift,
        "detect_data_drift",
        fake_detect_data_drift,
    )

    response = client.get(
        f"{BASE_URL}/drift",
        params={"deployment_id": "test-deployment"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve model drift metrics."
    )


def test_monitoring_health_endpoint_returns_200(monkeypatch):
    from app.api import ml_monitoring

    expected = {
        "deployment": {"deployment_id": "test-deployment"},
        "health_status": "HEALTHY",
        "alert_count": 0,
        "alerts": [],
    }

    def fake_get_model_health(**kwargs):
        assert kwargs["deployment_id"] == "test-deployment"
        assert kwargs["drift_limit"] == 10000
        return expected

    monkeypatch.setattr(
        ml_monitoring.health,
        "get_model_health",
        fake_get_model_health,
    )

    response = client.get(
        f"{BASE_URL}/health",
        params={"deployment_id": "test-deployment"},
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_monitoring_health_endpoint_accepts_filters(monkeypatch):
    from app.api import ml_monitoring

    captured = {}

    def fake_get_model_health(**kwargs):
        captured.update(kwargs)
        return {"health_status": "HEALTHY", "alerts": []}

    monkeypatch.setattr(
        ml_monitoring.health,
        "get_model_health",
        fake_get_model_health,
    )

    response = client.get(
        f"{BASE_URL}/health",
        params={
            "deployment_id": "test-deployment",
            "start_time": "2026-12-20T12:00:00Z",
            "end_time": "2026-12-21T12:00:00Z",
            "drift_limit": 500,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "deployment_id": "test-deployment",
        "start_time": "2026-12-20T12:00:00Z",
        "end_time": "2026-12-21T12:00:00Z",
        "drift_limit": 500,
    }


def test_monitoring_health_endpoint_requires_deployment_id():
    response = client.get(f"{BASE_URL}/health")

    assert response.status_code == 422


def test_monitoring_health_endpoint_rejects_invalid_drift_limits():
    for limit in ("0", "-1", "10001"):
        response = client.get(
            f"{BASE_URL}/health",
            params={
                "deployment_id": "test-deployment",
                "drift_limit": limit,
            },
        )

        assert response.status_code == 422


def test_monitoring_health_endpoint_rejects_invalid_timestamps():
    response = client.get(
        f"{BASE_URL}/health",
        params={
            "deployment_id": "test-deployment",
            "start_time": "not-a-date",
        },
    )

    assert response.status_code == 422


def test_monitoring_health_endpoint_rejects_timezone_naive_timestamps():
    response = client.get(
        f"{BASE_URL}/health",
        params={
            "deployment_id": "test-deployment",
            "start_time": "2026-12-21T12:00:00",
        },
    )

    assert response.status_code == 422


def test_monitoring_health_endpoint_rejects_reversed_time_ranges():
    response = client.get(
        f"{BASE_URL}/health",
        params={
            "deployment_id": "test-deployment",
            "start_time": "2026-12-21T12:00:00Z",
            "end_time": "2026-12-20T12:00:00Z",
        },
    )

    assert response.status_code == 422


def test_monitoring_health_endpoint_returns_422_for_service_validation(
    monkeypatch,
):
    from app.api import ml_monitoring

    def fake_get_model_health(**kwargs):
        raise ValueError("Deployment not found.")

    monkeypatch.setattr(
        ml_monitoring.health,
        "get_model_health",
        fake_get_model_health,
    )

    response = client.get(
        f"{BASE_URL}/health",
        params={"deployment_id": "missing-deployment"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Deployment not found."


def test_monitoring_health_endpoint_returns_500_for_unexpected_errors(
    monkeypatch,
):
    from app.api import ml_monitoring

    def fake_get_model_health(**kwargs):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(
        ml_monitoring.health,
        "get_model_health",
        fake_get_model_health,
    )

    response = client.get(
        f"{BASE_URL}/health",
        params={"deployment_id": "test-deployment"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve model health."
    )
from app.api import ml_monitoring


def test_monitoring_history_endpoint_returns_200(monkeypatch):
    expected = [
        {
            "snapshot_id": "snapshot-001",
            "deployment_id": "deployment-001",
            "health_status": "HEALTHY",
        }
    ]

    def fake_list_monitoring_snapshots(**kwargs):
        assert kwargs == {
            "deployment_id": None,
            "start_time": None,
            "end_time": None,
            "limit": 50,
            "offset": 0,
        }
        return expected

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "list_monitoring_snapshots",
        fake_list_monitoring_snapshots,
    )

    response = client.get(f"{BASE_URL}/history")

    assert response.status_code == 200
    assert response.json() == {
        "items": expected,
        "count": 1,
        "limit": 50,
        "offset": 0,
    }


def test_monitoring_history_endpoint_accepts_filters(monkeypatch):
    captured = {}

    def fake_list_monitoring_snapshots(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "list_monitoring_snapshots",
        fake_list_monitoring_snapshots,
    )

    response = client.get(
        f"{BASE_URL}/history",
        params={
            "deployment_id": "deployment-001",
            "start_time": "2026-12-20T12:00:00Z",
            "end_time": "2026-12-21T12:00:00Z",
            "limit": 100,
            "offset": 20,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "deployment_id": "deployment-001",
        "start_time": "2026-12-20T12:00:00Z",
        "end_time": "2026-12-21T12:00:00Z",
        "limit": 100,
        "offset": 20,
    }

    assert response.json() == {
        "items": [],
        "count": 0,
        "limit": 100,
        "offset": 20,
    }


def test_monitoring_history_endpoint_rejects_invalid_pagination():
    for params in (
        {"limit": 0},
        {"limit": 501},
        {"offset": -1},
    ):
        response = client.get(
            f"{BASE_URL}/history",
            params=params,
        )

        assert response.status_code == 422


def test_monitoring_history_endpoint_rejects_empty_deployment_id():
    response = client.get(
        f"{BASE_URL}/history",
        params={"deployment_id": ""},
    )

    assert response.status_code == 422


def test_monitoring_history_endpoint_rejects_invalid_timestamps():
    response = client.get(
        f"{BASE_URL}/history",
        params={"start_time": "not-a-date"},
    )

    assert response.status_code == 422


def test_monitoring_history_endpoint_rejects_timezone_naive_timestamps():
    response = client.get(
        f"{BASE_URL}/history",
        params={"start_time": "2026-12-21T12:00:00"},
    )

    assert response.status_code == 422


def test_monitoring_history_endpoint_rejects_reversed_time_ranges():
    response = client.get(
        f"{BASE_URL}/history",
        params={
            "start_time": "2026-12-21T12:00:00Z",
            "end_time": "2026-12-20T12:00:00Z",
        },
    )

    assert response.status_code == 422


def test_monitoring_history_endpoint_returns_422_for_service_validation(
    monkeypatch,
):
    def fake_list_monitoring_snapshots(**kwargs):
        raise ValueError("Invalid monitoring history filter.")

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "list_monitoring_snapshots",
        fake_list_monitoring_snapshots,
    )

    response = client.get(f"{BASE_URL}/history")

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Invalid monitoring history filter."
    )


def test_monitoring_history_endpoint_returns_500_for_unexpected_errors(
    monkeypatch,
):
    def fake_list_monitoring_snapshots(**kwargs):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "list_monitoring_snapshots",
        fake_list_monitoring_snapshots,
    )

    response = client.get(f"{BASE_URL}/history")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve monitoring history."
    )


def test_monitoring_history_snapshot_endpoint_returns_200(monkeypatch):
    expected = {
        "snapshot_id": "snapshot-001",
        "deployment_id": "deployment-001",
        "health_status": "HEALTHY",
    }

    def fake_get_monitoring_snapshot(snapshot_id):
        assert snapshot_id == "snapshot-001"
        return expected

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_snapshot",
        fake_get_monitoring_snapshot,
    )

    response = client.get(
        f"{BASE_URL}/history/snapshot-001"
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_monitoring_history_snapshot_endpoint_returns_404_when_missing(
    monkeypatch,
):
    def fake_get_monitoring_snapshot(snapshot_id):
        return None

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_snapshot",
        fake_get_monitoring_snapshot,
    )

    response = client.get(
        f"{BASE_URL}/history/missing-snapshot"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Monitoring snapshot not found."
    )


def test_monitoring_history_snapshot_endpoint_returns_500_for_unexpected_errors(
    monkeypatch,
):
    def fake_get_monitoring_snapshot(snapshot_id):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_snapshot",
        fake_get_monitoring_snapshot,
    )

    response = client.get(
        f"{BASE_URL}/history/snapshot-001"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve monitoring snapshot."
    )
from app.api import ml_monitoring


def test_monitoring_alerts_endpoint_returns_200(monkeypatch):
    expected = [
        {
            "alert_id": "alert-001",
            "deployment_id": "deployment-001",
            "status": "OPEN",
            "severity": "WARNING",
        }
    ]

    def fake_list_alerts(**kwargs):
        return expected

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "list_alerts",
        fake_list_alerts,
    )

    response = client.get(f"{BASE_URL}/alerts")

    assert response.status_code == 200
    assert response.json() == {
        "items": expected,
        "count": 1,
        "limit": 100,
        "offset": 0,
    }


def test_monitoring_alerts_endpoint_accepts_filters(monkeypatch):
    captured = {}

    def fake_list_alerts(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "list_alerts",
        fake_list_alerts,
    )

    response = client.get(
        f"{BASE_URL}/alerts",
        params={
            "deployment_id": "deployment-001",
            "status": "ACKNOWLEDGED",
            "severity": "CRITICAL",
            "limit": 25,
            "offset": 10,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "deployment_id": "deployment-001",
        "status": "ACKNOWLEDGED",
        "severity": "CRITICAL",
        "limit": 25,
        "offset": 10,
    }


def test_monitoring_alerts_endpoint_rejects_invalid_pagination():
    for params in (
        {"limit": 0},
        {"limit": 501},
        {"offset": -1},
    ):
        response = client.get(
            f"{BASE_URL}/alerts",
            params=params,
        )

        assert response.status_code == 422


def test_monitoring_alerts_endpoint_rejects_empty_deployment_id():
    response = client.get(
        f"{BASE_URL}/alerts",
        params={"deployment_id": ""},
    )

    assert response.status_code == 422


def test_monitoring_alerts_endpoint_returns_422_for_invalid_filters(
    monkeypatch,
):
    def fake_list_alerts(**kwargs):
        raise ValueError("Invalid alert status.")

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "list_alerts",
        fake_list_alerts,
    )

    response = client.get(
        f"{BASE_URL}/alerts",
        params={"status": "INVALID"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid alert status."


def test_monitoring_alerts_endpoint_returns_500_for_unexpected_errors(
    monkeypatch,
):
    def fake_list_alerts(**kwargs):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "list_alerts",
        fake_list_alerts,
    )

    response = client.get(f"{BASE_URL}/alerts")

    assert response.status_code == 500


def test_monitoring_alert_endpoint_returns_200(monkeypatch):
    expected = {
        "alert_id": "alert-001",
        "status": "OPEN",
        "severity": "WARNING",
    }

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "get_alert",
        lambda alert_id: expected,
    )

    response = client.get(
        f"{BASE_URL}/alerts/alert-001",
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_monitoring_alert_endpoint_returns_404_when_missing(
    monkeypatch,
):
    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "get_alert",
        lambda alert_id: None,
    )

    response = client.get(
        f"{BASE_URL}/alerts/missing-alert",
    )

    assert response.status_code == 404


def test_monitoring_alert_endpoint_returns_500_for_unexpected_errors(
    monkeypatch,
):
    def fake_get_alert(alert_id):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "get_alert",
        fake_get_alert,
    )

    response = client.get(
        f"{BASE_URL}/alerts/alert-001",
    )

    assert response.status_code == 500


def test_monitoring_alert_acknowledgement_returns_200(monkeypatch):
    expected = {
        "alert_id": "alert-001",
        "status": "ACKNOWLEDGED",
    }

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "acknowledge_alert",
        lambda alert_id: expected,
    )

    response = client.post(
        f"{BASE_URL}/alerts/alert-001/acknowledge",
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_monitoring_alert_acknowledgement_returns_404_when_missing(
    monkeypatch,
):
    def fake_acknowledge_alert(alert_id):
        raise ValueError("Alert not found.")

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "acknowledge_alert",
        fake_acknowledge_alert,
    )

    response = client.post(
        f"{BASE_URL}/alerts/missing-alert/acknowledge",
    )

    assert response.status_code == 404


def test_monitoring_alert_acknowledgement_returns_409_when_resolved(
    monkeypatch,
):
    def fake_acknowledge_alert(alert_id):
        raise ValueError(
            "A resolved alert cannot be acknowledged."
        )

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "acknowledge_alert",
        fake_acknowledge_alert,
    )

    response = client.post(
        f"{BASE_URL}/alerts/alert-001/acknowledge",
    )

    assert response.status_code == 409


def test_monitoring_alert_acknowledgement_returns_422_for_invalid_id(
    monkeypatch,
):
    def fake_acknowledge_alert(alert_id):
        raise ValueError("Alert ID is required.")

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "acknowledge_alert",
        fake_acknowledge_alert,
    )

    response = client.post(
        f"{BASE_URL}/alerts/alert-001/acknowledge",
    )

    assert response.status_code == 422


def test_monitoring_alert_acknowledgement_returns_500_for_unexpected_errors(
    monkeypatch,
):
    def fake_acknowledge_alert(alert_id):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        ml_monitoring.alert_service,
        "acknowledge_alert",
        fake_acknowledge_alert,
    )

    response = client.post(
        f"{BASE_URL}/alerts/alert-001/acknowledge",
    )

    assert response.status_code == 500

def test_monitoring_thresholds_endpoint_returns_default_values():
    response = client.get(f"{BASE_URL}/thresholds")

    assert response.status_code == 200
    assert response.json() == {
        "failure_rate": {
            "warning": 5.0,
            "critical": 10.0,
            "unit": "percent",
        },
        "average_latency": {
            "warning": 1000.0,
            "critical": 3000.0,
            "unit": "milliseconds",
        },
        "missing_input_rate": {
            "warning": 10.0,
            "critical": 25.0,
            "unit": "percent",
        },
    }


def test_monitoring_thresholds_endpoint_returns_custom_values(
    monkeypatch,
):
    from app.api import ml_monitoring

    monkeypatch.setattr(
        ml_monitoring.health,
        "FAILURE_RATE_WARNING_PERCENT",
        3.0,
    )
    monkeypatch.setattr(
        ml_monitoring.health,
        "FAILURE_RATE_CRITICAL_PERCENT",
        7.0,
    )

    response = client.get(f"{BASE_URL}/thresholds")

    assert response.status_code == 200
    assert response.json()["failure_rate"] == {
        "warning": 3.0,
        "critical": 7.0,
        "unit": "percent",
    }


def test_monitoring_thresholds_endpoint_is_read_only():
    response = client.get(f"{BASE_URL}/thresholds")

    assert response.status_code == 200

# ---------------------------------------------------------------------------
# Monitoring analytics API tests
# ---------------------------------------------------------------------------

def test_get_monitoring_analytics_success(monkeypatch):
    expected = {
        "filters": {
            "deployment_id": None,
            "start_time": None,
            "end_time": None,
        },
        "summary": {
            "snapshot_count": 2,
            "alert_count": 1,
            "deployment_count": 1,
        },
        "health_distribution": {
            "HEALTHY": 1,
            "WARNING": 1,
            "CRITICAL": 0,
        },
        "alert_severity_distribution": {
            "CRITICAL": 0,
            "WARNING": 1,
            "INFO": 0,
        },
        "deployment_breakdown": [
            {
                "deployment_id": "deployment-123",
                "snapshot_count": 2,
            }
        ],
        "daily_trends": [],
    }

    def fake_analytics(**kwargs):
        assert kwargs == {
            "deployment_id": None,
            "start_time": None,
            "end_time": None,
        }
        return expected

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_analytics",
        fake_analytics,
    )

    response = client.get(f"{BASE_URL}/analytics")

    assert response.status_code == 200
    assert response.json() == expected


def test_get_monitoring_analytics_with_filters(monkeypatch):
    expected = {
        "filters": {
            "deployment_id": "deployment-123",
            "start_time": "2026-12-01T00:00:00+00:00",
            "end_time": "2026-12-21T23:59:59+00:00",
        },
        "summary": {
            "snapshot_count": 1,
            "alert_count": 0,
            "deployment_count": 1,
        },
        "health_distribution": {},
        "alert_severity_distribution": {},
        "deployment_breakdown": [],
        "daily_trends": [],
    }

    def fake_analytics(**kwargs):
        assert kwargs == {
            "deployment_id": "deployment-123",
            "start_time": "2026-12-01T00:00:00+00:00",
            "end_time": "2026-12-21T23:59:59+00:00",
        }
        return expected

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_analytics",
        fake_analytics,
    )

    response = client.get(
        f"{BASE_URL}/analytics",
        params={
            "deployment_id": "deployment-123",
            "start_time": "2026-12-01T00:00:00+00:00",
            "end_time": "2026-12-21T23:59:59+00:00",
        },
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_get_monitoring_analytics_rejects_empty_deployment_id():
    response = client.get(
        f"{BASE_URL}/analytics",
        params={"deployment_id": ""},
    )

    assert response.status_code == 422


def test_get_monitoring_analytics_rejects_invalid_timestamp():
    response = client.get(
        f"{BASE_URL}/analytics",
        params={"start_time": "not-a-date"},
    )

    assert response.status_code == 422


def test_get_monitoring_analytics_rejects_timezone_naive_timestamp():
    response = client.get(
        f"{BASE_URL}/analytics",
        params={"start_time": "2026-12-01T10:00:00"},
    )

    assert response.status_code == 422


def test_get_monitoring_analytics_rejects_reversed_time_range():
    response = client.get(
        f"{BASE_URL}/analytics",
        params={
            "start_time": "2026-12-21T12:00:00+00:00",
            "end_time": "2026-12-01T12:00:00+00:00",
        },
    )

    assert response.status_code == 422


def test_get_monitoring_analytics_maps_value_error_to_422(monkeypatch):
    def fake_analytics(**kwargs):
        raise ValueError("Invalid analytics filter.")

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_analytics",
        fake_analytics,
    )

    response = client.get(f"{BASE_URL}/analytics")

    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid analytics filter."


def test_get_monitoring_analytics_maps_unexpected_error_to_500(monkeypatch):
    def fake_analytics(**kwargs):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        ml_monitoring.monitoring_history,
        "get_monitoring_analytics",
        fake_analytics,
    )

    response = client.get(f"{BASE_URL}/analytics")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve monitoring analytics."
    )


def test_monitoring_scheduler_status_returns_status(monkeypatch):
    expected = {
        "running": True,
        "cycle_active": False,
        "interval_seconds": 60,
        "last_cycle": {
            "cycle_status": "COMPLETED",
            "total_active_deployments": 1,
            "successful": 1,
            "partial": 0,
            "skipped": 0,
            "failed": 0,
            "results": [],
        },
    }

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "get_scheduler_status",
        lambda: expected,
    )

    response = client.get(f"{BASE_URL}/scheduler/status")

    assert response.status_code == 200
    assert response.json() == expected


def test_monitoring_scheduler_status_when_not_running(monkeypatch):
    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "get_scheduler_status",
        lambda: {
            "running": False,
            "cycle_active": False,
            "interval_seconds": None,
            "last_cycle": None,
        },
    )

    response = client.get(f"{BASE_URL}/scheduler/status")

    assert response.status_code == 200
    assert response.json()["running"] is False
    assert response.json()["cycle_active"] is False
    assert response.json()["last_cycle"] is None


def test_monitoring_scheduler_status_returns_previous_cycle(monkeypatch):
    previous_cycle = {
        "cycle_status": "COMPLETED_WITH_ERRORS",
        "total_active_deployments": 2,
        "successful": 1,
        "partial": 1,
        "skipped": 0,
        "failed": 0,
        "results": [],
    }

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "get_scheduler_status",
        lambda: {
            "running": True,
            "cycle_active": False,
            "interval_seconds": 60,
            "last_cycle": previous_cycle,
        },
    )

    response = client.get(f"{BASE_URL}/scheduler/status")

    assert response.status_code == 200
    assert response.json()["last_cycle"] == previous_cycle
    assert (
        response.json()["last_cycle"]["cycle_status"]
        == "COMPLETED_WITH_ERRORS"
    )


def test_monitoring_scheduler_status_maps_retrieval_failure(monkeypatch):
    def failing_status():
        raise RuntimeError("Status unavailable")

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "get_scheduler_status",
        failing_status,
    )

    response = client.get(f"{BASE_URL}/scheduler/status")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve monitoring scheduler status."
    )


def test_manual_monitoring_cycle_success(monkeypatch):
    expected = {
        "cycle_status": "COMPLETED",
        "total_active_deployments": 1,
        "successful": 1,
        "partial": 0,
        "skipped": 0,
        "failed": 0,
        "results": [],
    }

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "is_monitoring_cycle_active",
        lambda: False,
    )

    async def successful_cycle(*, reject_if_active=False):
        return expected

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "run_monitoring_cycle",
        successful_cycle,
    )

    response = client.post(f"{BASE_URL}/scheduler/run")

    assert response.status_code == 200
    assert response.json() == expected


def test_manual_monitoring_cycle_completed_with_errors(monkeypatch):
    expected = {
        "cycle_status": "COMPLETED_WITH_ERRORS",
        "total_active_deployments": 2,
        "successful": 1,
        "partial": 1,
        "skipped": 0,
        "failed": 0,
        "results": [],
    }

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "is_monitoring_cycle_active",
        lambda: False,
    )

    async def partial_cycle(*, reject_if_active=False):
        return expected

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "run_monitoring_cycle",
        partial_cycle,
    )

    response = client.post(f"{BASE_URL}/scheduler/run")

    assert response.status_code == 207
    assert response.json() == expected


def test_manual_monitoring_cycle_failed(monkeypatch):
    expected = {
        "cycle_status": "FAILED",
        "total_active_deployments": 0,
        "successful": 0,
        "partial": 0,
        "skipped": 0,
        "failed": 0,
        "results": [],
        "error": "Deployment listing failed",
    }

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "is_monitoring_cycle_active",
        lambda: False,
    )

    async def failed_cycle(*, reject_if_active=False):
        return expected

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "run_monitoring_cycle",
        failed_cycle,
    )

    response = client.post(f"{BASE_URL}/scheduler/run")

    assert response.status_code == 500
    assert response.json()["detail"] == expected


def test_manual_monitoring_cycle_execution_failure(monkeypatch):
    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "is_monitoring_cycle_active",
        lambda: False,
    )

    async def failing_cycle(*, reject_if_active=False):
        raise RuntimeError("Unexpected cycle failure")

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "run_monitoring_cycle",
        failing_cycle,
    )

    response = client.post(f"{BASE_URL}/scheduler/run")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to execute monitoring cycle."
    )


def test_manual_monitoring_cycle_rejects_concurrent_execution(monkeypatch):
    async def should_not_run(*, reject_if_active=False):
        assert reject_if_active is True
        raise ml_monitoring.scheduler.MonitoringCycleAlreadyRunningError(
            "A monitoring cycle is already in progress."
        )

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "run_monitoring_cycle",
        should_not_run,
    )

    response = client.post(f"{BASE_URL}/scheduler/run")

    assert response.status_code == 409
    assert response.json()["detail"] == (
        "A monitoring cycle is already in progress."
    )


@pytest.mark.asyncio
async def test_manual_monitoring_requests_are_atomically_serialized(monkeypatch):
    from app.api import ml_monitoring

    started = asyncio.Event()
    release = asyncio.Event()
    execution_count = 0

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "_CYCLE_LOCK",
        asyncio.Lock(),
    )
    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "_LAST_CYCLE_RESULT",
        None,
    )
    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "_list_active_deployments",
        lambda: [{"deployment_id": "deployment-1"}],
    )

    async def slow_evaluate(deployment):
        nonlocal execution_count
        execution_count += 1

        if execution_count == 1:
            started.set()
            await release.wait()

        return {
            "deployment_id": deployment["deployment_id"],
            "status": "SUCCESS",
            "health_status": "HEALTHY",
        }

    monkeypatch.setattr(
        ml_monitoring.scheduler,
        "_evaluate_deployment",
        slow_evaluate,
    )

    first_request = asyncio.create_task(
        ml_monitoring.run_monitoring_scheduler_cycle()
    )
    await started.wait()

    with pytest.raises(HTTPException) as competing_error:
        await ml_monitoring.run_monitoring_scheduler_cycle()

    assert competing_error.value.status_code == 409
    assert execution_count == 1

    release.set()
    first_result = await first_request

    assert first_result["cycle_status"] == "COMPLETED"
    assert ml_monitoring.scheduler.is_monitoring_cycle_active() is False

    subsequent_result = await ml_monitoring.run_monitoring_scheduler_cycle()

    assert subsequent_result["cycle_status"] == "COMPLETED"
    assert execution_count == 2
    assert ml_monitoring.scheduler.is_monitoring_cycle_active() is False

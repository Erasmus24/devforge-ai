from unittest.mock import patch

import pytest

from app.services import ml_health_service as health


@pytest.fixture
def healthy_metrics():
    return {
        "metrics": {
            "total_requests": 100,
            "completed_requests": 100,
            "successful_requests": 99,
            "failed_requests": 1,
            "pending_requests": 0,
            "success_rate_percent": 99.0,
            "failure_rate_percent": 1.0,
            "average_latency_ms": 250.0,
            "maximum_latency_ms": 500.0,
            "latency_sample_count": 100,
        }
    }


@pytest.fixture
def healthy_performance():
    return {
        "successful_request_count": 99,
        "input_statistics": {
            "record_count": 99,
            "feature_count": 1,
            "features": {
                "age": {
                    "observed_count": 95,
                    "missing_count": 4,
                }
            },
        },
        "output_statistics": {
            "prediction_count": 99,
        },
    }


@pytest.fixture
def healthy_drift():
    return {
        "overall_drift_level": "LOW",
        "features": {
            "age": {
                "drift_level": "LOW",
                "drift_score": 0.02,
            }
        },
    }


@pytest.fixture
def active_deployment():
    return {
        "deployment_id": "deployment-123",
        "deployment_name": "Test Deployment",
        "model_name": "Test Model",
        "model_version": "1",
        "status": "ACTIVE",
        "error_message": None,
    }


def test_healthy_deployment_returns_healthy_status(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    with (
        patch.object(
            health.deployments,
            "get_deployment",
            return_value=active_deployment,
        ),
        patch.object(
            health.monitoring,
            "get_prediction_metrics",
            return_value=healthy_metrics,
        ),
        patch.object(
            health.performance,
            "get_model_performance_metrics",
            return_value=healthy_performance,
        ),
        patch.object(
            health.drift,
            "detect_data_drift",
            return_value=healthy_drift,
        ),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "HEALTHY"
    assert result["alerts"] == []
    assert result["deployment"]["status"] == "ACTIVE"
    assert result["metrics"]["prediction"] == healthy_metrics
    assert result["metrics"]["performance"] == healthy_performance
    assert result["metrics"]["drift"] == healthy_drift
    assert "input_statistics" not in result
    assert "drift" not in result


def test_failed_deployment_returns_critical_status(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    active_deployment["status"] = "FAILED"

    with (
        patch.object(
            health.deployments,
            "get_deployment",
            return_value=active_deployment,
        ),
        patch.object(
            health.monitoring,
            "get_prediction_metrics",
            return_value=healthy_metrics,
        ),
        patch.object(
            health.performance,
            "get_model_performance_metrics",
            return_value=healthy_performance,
        ),
        patch.object(
            health.drift,
            "detect_data_drift",
            return_value=healthy_drift,
        ),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "CRITICAL"
    assert any(
        alert["code"] == "DEPLOYMENT_FAILED"
        for alert in result["alerts"]
    )


def test_stopped_deployment_returns_warning(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    active_deployment["status"] = "STOPPED"

    with (
        patch.object(
            health.deployments,
            "get_deployment",
            return_value=active_deployment,
        ),
        patch.object(
            health.monitoring,
            "get_prediction_metrics",
            return_value=healthy_metrics,
        ),
        patch.object(
            health.performance,
            "get_model_performance_metrics",
            return_value=healthy_performance,
        ),
        patch.object(
            health.drift,
            "detect_data_drift",
            return_value=healthy_drift,
        ),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "WARNING"
    assert any(
        alert["code"] == "DEPLOYMENT_STOPPED"
        for alert in result["alerts"]
    )


def test_critical_failure_rate_generates_alert(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_metrics["metrics"]["failure_rate_percent"] = 15.0

    with (
        patch.object(
            health.deployments,
            "get_deployment",
            return_value=active_deployment,
        ),
        patch.object(
            health.monitoring,
            "get_prediction_metrics",
            return_value=healthy_metrics,
        ),
        patch.object(
            health.performance,
            "get_model_performance_metrics",
            return_value=healthy_performance,
        ),
        patch.object(
            health.drift,
            "detect_data_drift",
            return_value=healthy_drift,
        ),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "CRITICAL"
    assert any(
        alert["code"] == "HIGH_FAILURE_RATE"
        for alert in result["alerts"]
    )


def test_moderate_drift_generates_warning(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_drift["overall_drift_level"] = "MODERATE"

    with (
        patch.object(
            health.deployments,
            "get_deployment",
            return_value=active_deployment,
        ),
        patch.object(
            health.monitoring,
            "get_prediction_metrics",
            return_value=healthy_metrics,
        ),
        patch.object(
            health.performance,
            "get_model_performance_metrics",
            return_value=healthy_performance,
        ),
        patch.object(
            health.drift,
            "detect_data_drift",
            return_value=healthy_drift,
        ),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "WARNING"
    alert = next(
        alert for alert in result["alerts"]
        if alert["code"] == "MODERATE_DATA_DRIFT"
    )
    assert alert["severity"] == "WARNING"


def test_significant_drift_generates_critical_alert(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_drift["overall_drift_level"] = "SIGNIFICANT"

    with (
        patch.object(
            health.deployments,
            "get_deployment",
            return_value=active_deployment,
        ),
        patch.object(
            health.monitoring,
            "get_prediction_metrics",
            return_value=healthy_metrics,
        ),
        patch.object(
            health.performance,
            "get_model_performance_metrics",
            return_value=healthy_performance,
        ),
        patch.object(
            health.drift,
            "detect_data_drift",
            return_value=healthy_drift,
        ),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "CRITICAL"
    alert = next(
        alert for alert in result["alerts"]
        if alert["code"] == "SIGNIFICANT_DATA_DRIFT"
    )
    assert alert["severity"] == "CRITICAL"



def test_low_confidence_significant_drift_generates_warning(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_drift["overall_drift_level"] = "SIGNIFICANT"
    healthy_drift["sample_confidence"] = {
        "status": "INSUFFICIENT_SAMPLE",
        "observation_count": 4,
        "minimum_observations": 30,
    }

    with (
        patch.object(health.deployments, "get_deployment", return_value=active_deployment),
        patch.object(health.monitoring, "get_prediction_metrics", return_value=healthy_metrics),
        patch.object(health.performance, "get_model_performance_metrics", return_value=healthy_performance),
        patch.object(health.drift, "detect_data_drift", return_value=healthy_drift),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "WARNING"

    alert = next(
        alert for alert in result["alerts"]
        if alert["code"] == "LOW_CONFIDENCE_DATA_DRIFT"
    )
    assert alert["severity"] == "WARNING"
    assert alert["value"] == 4
    assert alert["threshold"] == 30
    assert not any(
        alert["code"] == "SIGNIFICANT_DATA_DRIFT"
        for alert in result["alerts"]
    )


def test_unseen_features_remain_critical_with_insufficient_sample(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_drift["overall_drift_level"] = "SIGNIFICANT"
    healthy_drift["sample_confidence"] = {
        "status": "INSUFFICIENT_SAMPLE",
        "observation_count": 4,
        "minimum_observations": 30,
    }
    healthy_drift["unseen_features"] = ["new_feature"]

    with (
        patch.object(health.deployments, "get_deployment", return_value=active_deployment),
        patch.object(health.monitoring, "get_prediction_metrics", return_value=healthy_metrics),
        patch.object(health.performance, "get_model_performance_metrics", return_value=healthy_performance),
        patch.object(health.drift, "detect_data_drift", return_value=healthy_drift),
    ):
        result = health.get_model_health("deployment-123")

    assert result["health_status"] == "CRITICAL"
    assert any(
        alert["code"] == "UNSEEN_FEATURES_DETECTED"
        and alert["severity"] == "CRITICAL"
        for alert in result["alerts"]
    )
    assert result["metrics"]["drift"]["overall_drift_level"] == "SIGNIFICANT"
    assert result["metrics"]["drift"]["unseen_features"] == ["new_feature"]

def test_missing_deployment_raises_value_error():
    with patch.object(
        health.deployments,
        "get_deployment",
        return_value=None,
    ):
        with pytest.raises(ValueError, match="Deployment not found"):
            health.get_model_health("unknown")


def test_high_average_latency_creates_critical_alert(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_metrics["metrics"]["average_latency_ms"] = 3500.0

    with (
        patch.object(health.deployments, "get_deployment", return_value=active_deployment),
        patch.object(health.monitoring, "get_prediction_metrics", return_value=healthy_metrics),
        patch.object(health.performance, "get_model_performance_metrics", return_value=healthy_performance),
        patch.object(health.drift, "detect_data_drift", return_value=healthy_drift),
    ):
        result = health.get_model_health(active_deployment["deployment_id"])

    assert result["health_status"] == "CRITICAL"
    assert any(
        alert["code"] == "HIGH_AVERAGE_LATENCY"
        for alert in result["alerts"]
    )


def test_high_missing_input_rate_creates_critical_alert(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_performance["input_statistics"]["features"]["age"] = {
        "observed_count": 70,
        "missing_count": 30,
    }

    with (
        patch.object(health.deployments, "get_deployment", return_value=active_deployment),
        patch.object(health.monitoring, "get_prediction_metrics", return_value=healthy_metrics),
        patch.object(health.performance, "get_model_performance_metrics", return_value=healthy_performance),
        patch.object(health.drift, "detect_data_drift", return_value=healthy_drift),
    ):
        result = health.get_model_health(active_deployment["deployment_id"])

    assert result["health_status"] == "CRITICAL"
    assert any(
        alert["code"] == "HIGH_MISSING_INPUT_RATE"
        for alert in result["alerts"]
    )


def test_no_completed_predictions_creates_warning(
    healthy_metrics,
    healthy_performance,
    healthy_drift,
    active_deployment,
):
    healthy_metrics["metrics"]["completed_requests"] = 0
    healthy_metrics["metrics"]["average_latency_ms"] = None
    healthy_metrics["metrics"]["failure_rate_percent"] = 0.0

    with (
        patch.object(health.deployments, "get_deployment", return_value=active_deployment),
        patch.object(health.monitoring, "get_prediction_metrics", return_value=healthy_metrics),
        patch.object(health.performance, "get_model_performance_metrics", return_value=healthy_performance),
        patch.object(health.drift, "detect_data_drift", return_value=healthy_drift),
    ):
        result = health.get_model_health(active_deployment["deployment_id"])

    assert result["health_status"] == "WARNING"
    assert any(
        alert["code"] == "NO_COMPLETED_PREDICTIONS"
        for alert in result["alerts"]
    )


def test_unavailable_drift_assessment_creates_warning(
    healthy_metrics,
    healthy_performance,
    active_deployment,
):
    with (
        patch.object(health.deployments, "get_deployment", return_value=active_deployment),
        patch.object(health.monitoring, "get_prediction_metrics", return_value=healthy_metrics),
        patch.object(health.performance, "get_model_performance_metrics", return_value=healthy_performance),
        patch.object(
            health.drift,
            "detect_data_drift",
            side_effect=ValueError("No drift baseline is available."),
        ),
    ):
        result = health.get_model_health(active_deployment["deployment_id"])

    assert result["health_status"] == "WARNING"
    alert = next(
        alert for alert in result["alerts"]
        if alert["code"] == "DRIFT_ASSESSMENT_UNAVAILABLE"
    )
    assert alert["severity"] == "WARNING"
    assert result["metrics"]["drift"]["overall_drift_level"] == "UNKNOWN"

def test_threshold_uses_default_when_environment_variable_is_missing(
    monkeypatch,
):
    monkeypatch.delenv("ML_TEST_THRESHOLD", raising=False)

    assert health._get_threshold("ML_TEST_THRESHOLD", 5.0) == 5.0


def test_threshold_loads_custom_environment_value(monkeypatch):
    monkeypatch.setenv("ML_TEST_THRESHOLD", "7.5")

    assert health._get_threshold("ML_TEST_THRESHOLD", 5.0) == 7.5


@pytest.mark.parametrize(
    "value",
    ["invalid", "NaN", "inf", "-inf", "-1"],
)
def test_threshold_rejects_invalid_environment_values(
    monkeypatch,
    value,
):
    monkeypatch.setenv("ML_TEST_THRESHOLD", value)

    with pytest.raises(ValueError):
        health._get_threshold("ML_TEST_THRESHOLD", 5.0)


@pytest.mark.parametrize(
    "warning,critical",
    [
        (10.0, 10.0),
        (15.0, 10.0),
    ],
)
def test_threshold_validation_rejects_invalid_pairs(
    monkeypatch,
    warning,
    critical,
):
    monkeypatch.setattr(
        health,
        "FAILURE_RATE_WARNING_PERCENT",
        warning,
    )
    monkeypatch.setattr(
        health,
        "FAILURE_RATE_CRITICAL_PERCENT",
        critical,
    )

    with pytest.raises(ValueError, match="warning threshold"):
        health._validate_threshold_pairs()


def test_custom_failure_threshold_generates_warning(monkeypatch):
    monkeypatch.setattr(
        health,
        "FAILURE_RATE_WARNING_PERCENT",
        2.0,
    )
    monkeypatch.setattr(
        health,
        "FAILURE_RATE_CRITICAL_PERCENT",
        8.0,
    )

    alerts = []

    health._evaluate_prediction_metrics(
        {
            "completed_requests": 100,
            "failure_rate_percent": 3.0,
        },
        alerts,
    )

    assert len(alerts) == 1
    assert alerts[0]["code"] == "ELEVATED_FAILURE_RATE"
    assert alerts[0]["threshold"] == 2.0


def test_custom_failure_threshold_generates_critical_alert(
    monkeypatch,
):
    monkeypatch.setattr(
        health,
        "FAILURE_RATE_WARNING_PERCENT",
        2.0,
    )
    monkeypatch.setattr(
        health,
        "FAILURE_RATE_CRITICAL_PERCENT",
        8.0,
    )

    alerts = []

    health._evaluate_prediction_metrics(
        {
            "completed_requests": 100,
            "failure_rate_percent": 9.0,
        },
        alerts,
    )

    assert len(alerts) == 1
    assert alerts[0]["code"] == "HIGH_FAILURE_RATE"
    assert alerts[0]["threshold"] == 8.0
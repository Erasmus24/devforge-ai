import math
import os

from datetime import datetime, timezone
from typing import Any

from app.services import (
    ml_deployment_service as deployments,
    ml_drift_detection_service as drift,
    ml_monitoring_service as monitoring,
    ml_performance_monitoring_service as performance,
)


def _get_threshold(
    environment_variable: str,
    default: float,
) -> float:
    """Load and validate a monitoring threshold."""
    raw_value = os.getenv(environment_variable)

    if raw_value is None:
        return default

    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{environment_variable} must be a valid number."
        ) from exc

    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{environment_variable} must be a finite, non-negative number."
        )

    return value


# Configurable operational thresholds.
FAILURE_RATE_WARNING_PERCENT = _get_threshold(
    "ML_FAILURE_RATE_WARNING_PERCENT", 5.0
)
FAILURE_RATE_CRITICAL_PERCENT = _get_threshold(
    "ML_FAILURE_RATE_CRITICAL_PERCENT", 10.0
)

AVERAGE_LATENCY_WARNING_MS = _get_threshold(
    "ML_AVERAGE_LATENCY_WARNING_MS", 1000.0
)
AVERAGE_LATENCY_CRITICAL_MS = _get_threshold(
    "ML_AVERAGE_LATENCY_CRITICAL_MS", 3000.0
)

MISSING_RATE_WARNING_PERCENT = _get_threshold(
    "ML_MISSING_RATE_WARNING_PERCENT", 10.0
)
MISSING_RATE_CRITICAL_PERCENT = _get_threshold(
    "ML_MISSING_RATE_CRITICAL_PERCENT", 25.0
)


def _validate_threshold_pairs() -> None:
    """Ensure warning thresholds remain below critical thresholds."""
    threshold_pairs = (
        (
            "failure rate",
            FAILURE_RATE_WARNING_PERCENT,
            FAILURE_RATE_CRITICAL_PERCENT,
        ),
        (
            "average latency",
            AVERAGE_LATENCY_WARNING_MS,
            AVERAGE_LATENCY_CRITICAL_MS,
        ),
        (
            "missing input rate",
            MISSING_RATE_WARNING_PERCENT,
            MISSING_RATE_CRITICAL_PERCENT,
        ),
    )

    for name, warning, critical in threshold_pairs:
        if warning >= critical:
            raise ValueError(
                f"The {name} warning threshold must be lower "
                "than its critical threshold."
            )


_validate_threshold_pairs()


def _create_alert(
    *,
    code: str,
    severity: str,
    message: str,
    metric: str,
    value: Any = None,
    threshold: Any = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "metric": metric,
        "value": value,
        "threshold": threshold,
    }


def _evaluate_deployment(
    deployment: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> None:
    status = deployment.get("status")

    if status == "FAILED":
        alerts.append(_create_alert(
            code="DEPLOYMENT_FAILED",
            severity="CRITICAL",
            message="The model deployment has failed.",
            metric="deployment_status",
            value=status,
        ))
    elif status == "STOPPED":
        alerts.append(_create_alert(
            code="DEPLOYMENT_STOPPED",
            severity="WARNING",
            message="The model deployment is stopped.",
            metric="deployment_status",
            value=status,
        ))
    elif status != "ACTIVE":
        alerts.append(_create_alert(
            code="UNKNOWN_DEPLOYMENT_STATUS",
            severity="CRITICAL",
            message="The deployment has an unrecognized status.",
            metric="deployment_status",
            value=status,
        ))

    error_message = deployment.get("error_message")

    if error_message and status != "FAILED":
        alerts.append(_create_alert(
            code="DEPLOYMENT_ERROR",
            severity="WARNING",
            message="The deployment has a recorded error.",
            metric="deployment_error",
            value=error_message,
        ))


def _evaluate_prediction_metrics(
    metrics: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> None:
    completed = metrics.get("completed_requests", 0)

    if completed == 0:
        alerts.append(_create_alert(
            code="NO_COMPLETED_PREDICTIONS",
            severity="WARNING",
            message="No completed predictions were recorded.",
            metric="completed_requests",
            value=completed,
            threshold=1,
        ))
        return

    failure_rate = metrics.get("failure_rate_percent")

    if failure_rate is None:
        return

    if failure_rate >= FAILURE_RATE_CRITICAL_PERCENT:
        alerts.append(_create_alert(
            code="HIGH_FAILURE_RATE",
            severity="CRITICAL",
            message="The model failure rate is critically high.",
            metric="failure_rate_percent",
            value=failure_rate,
            threshold=FAILURE_RATE_CRITICAL_PERCENT,
        ))
    elif failure_rate >= FAILURE_RATE_WARNING_PERCENT:
        alerts.append(_create_alert(
            code="ELEVATED_FAILURE_RATE",
            severity="WARNING",
            message="The model failure rate is elevated.",
            metric="failure_rate_percent",
            value=failure_rate,
            threshold=FAILURE_RATE_WARNING_PERCENT,
        ))


def _evaluate_performance_metrics(
    metrics: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> None:
    average_latency = metrics.get("average_latency_ms")

    if average_latency is None:
        return

    if average_latency >= AVERAGE_LATENCY_CRITICAL_MS:
        alerts.append(_create_alert(
            code="HIGH_AVERAGE_LATENCY",
            severity="CRITICAL",
            message="The model average latency is critically high.",
            metric="average_latency_ms",
            value=average_latency,
            threshold=AVERAGE_LATENCY_CRITICAL_MS,
        ))
    elif average_latency >= AVERAGE_LATENCY_WARNING_MS:
        alerts.append(_create_alert(
            code="ELEVATED_AVERAGE_LATENCY",
            severity="WARNING",
            message="The model average latency is elevated.",
            metric="average_latency_ms",
            value=average_latency,
            threshold=AVERAGE_LATENCY_WARNING_MS,
        ))


def _evaluate_input_metrics(
    metrics: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> None:
    missing_rate = metrics.get("missing_input_rate_percent")

    if missing_rate is None:
        return

    if missing_rate >= MISSING_RATE_CRITICAL_PERCENT:
        alerts.append(_create_alert(
            code="HIGH_MISSING_INPUT_RATE",
            severity="CRITICAL",
            message="The model missing input rate is critically high.",
            metric="missing_input_rate_percent",
            value=missing_rate,
            threshold=MISSING_RATE_CRITICAL_PERCENT,
        ))
    elif missing_rate >= MISSING_RATE_WARNING_PERCENT:
        alerts.append(_create_alert(
            code="ELEVATED_MISSING_INPUT_RATE",
            severity="WARNING",
            message="The model missing input rate is elevated.",
            metric="missing_input_rate_percent",
            value=missing_rate,
            threshold=MISSING_RATE_WARNING_PERCENT,
        ))


def _calculate_missing_input_rate(
    input_statistics: dict[str, Any],
) -> dict[str, Any]:
    """Calculate the overall missing input percentage across features."""
    features = input_statistics.get("features", {})

    total_observations = 0
    total_missing = 0

    for feature_metrics in features.values():
        observed = feature_metrics.get("observed_count", 0)
        missing = feature_metrics.get("missing_count", 0)

        total_observations += observed + missing
        total_missing += missing

    missing_rate = (
        total_missing / total_observations * 100
        if total_observations
        else 0.0
    )

    return {
        "total_observations": total_observations,
        "missing_count": total_missing,
        "missing_input_rate_percent": missing_rate,
    }


def _evaluate_drift(
    drift_result: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> None:
    """Evaluate drift severity, sample confidence and unseen features."""
    unseen_features = drift_result.get("unseen_features", [])

    if unseen_features:
        alerts.append(_create_alert(
            code="UNSEEN_FEATURES_DETECTED",
            severity="CRITICAL",
            message="Previously unseen input features have been detected.",
            metric="unseen_features",
            value=unseen_features,
        ))

    drift_level = drift_result.get(
        "overall_drift_level",
        "UNKNOWN",
    )

    confidence = drift_result.get("sample_confidence", {})

    insufficient_sample = (
        confidence.get("status") == "INSUFFICIENT_SAMPLE"
    )

    if drift_level == "SIGNIFICANT":
        if insufficient_sample and not unseen_features:
            alerts.append(_create_alert(
                code="LOW_CONFIDENCE_DATA_DRIFT",
                severity="WARNING",
                message=(
                    "Significant data drift was detected, "
                    "but the sample size is insufficient."
                ),
                metric="data_drift",
                value=confidence.get("observation_count"),
                threshold=confidence.get("minimum_observations"),
            ))
        elif not unseen_features:
            alerts.append(_create_alert(
                code="SIGNIFICANT_DATA_DRIFT",
                severity="CRITICAL",
                message="Significant data drift has been detected.",
                metric="data_drift",
                value=drift_level,
            ))

    elif drift_level == "MODERATE":
        alerts.append(_create_alert(
            code="MODERATE_DATA_DRIFT",
            severity="WARNING",
            message="Moderate data drift has been detected.",
            metric="data_drift",
            value=drift_level,
        ))


def get_model_health(
    deployment_id: str,
    start_time: str | None = None,
    end_time: str | None = None,
    drift_limit: int = 10000,
) -> dict[str, Any]:
    """Evaluate deployment health using monitoring, drift and performance data."""
    deployment = deployments.get_deployment(deployment_id)

    if deployment is None:
        raise ValueError("Deployment not found.")

    prediction_result = monitoring.get_prediction_metrics(
        deployment_id=deployment_id,
        start_time=start_time,
        end_time=end_time,
    )

    prediction_metrics = prediction_result.get("metrics", {})

    performance_metrics = performance.get_model_performance_metrics(
        deployment_id=deployment_id,
        start_time=start_time,
        end_time=end_time,
    )

    alerts: list[dict[str, Any]] = []

    _evaluate_deployment(deployment, alerts)
    _evaluate_prediction_metrics(prediction_metrics, alerts)
    _evaluate_performance_metrics(prediction_metrics, alerts)

    missing_input_metrics = _calculate_missing_input_rate(
        performance_metrics.get("input_statistics", {})
    )
    _evaluate_input_metrics(missing_input_metrics, alerts)

    drift_error = None

    try:
        drift_result = drift.detect_data_drift(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
            limit=drift_limit,
        )
    except ValueError as exc:
        drift_error = str(exc)
        drift_result = {
            "overall_drift_level": "UNKNOWN",
            "error": drift_error,
        }

        alerts.append(_create_alert(
            code="DRIFT_ASSESSMENT_UNAVAILABLE",
            severity="WARNING",
            message="The data drift assessment is unavailable.",
            metric="data_drift",
            value=drift_error,
        ))
    else:
        _evaluate_drift(drift_result, alerts)

    critical_count = sum(
        alert["severity"] == "CRITICAL"
        for alert in alerts
    )
    warning_count = sum(
        alert["severity"] == "WARNING"
        for alert in alerts
    )

    if critical_count:
        health_status = "CRITICAL"
    elif warning_count:
        health_status = "WARNING"
    else:
        health_status = "HEALTHY"

    return {
        "deployment": deployment,
        "health_status": health_status,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "alert_count": len(alerts),
        "critical_alert_count": critical_count,
        "warning_alert_count": warning_count,
        "alerts": alerts,
        "metrics": {
            "prediction": prediction_result,
            "performance": performance_metrics,
            "drift": drift_result,
        },
    }
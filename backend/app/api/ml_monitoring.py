from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from app.services import ml_monitoring_service as monitoring
from app.services import ml_drift_detection_service as drift
from app.services import ml_health_service as health
from app.services import (
    ml_performance_monitoring_service as performance,
)
from app.services import (
    ml_monitoring_history_service as monitoring_history,
)
from app.services import (
    ml_alert_service as alert_service,
)
from app.services import ml_monitoring_scheduler as scheduler


router = APIRouter(
    prefix="/api/ai/model-studio/monitoring",
    tags=["Model Studio - Monitoring"],
)


def validate_time_range(
    start_time: str | None,
    end_time: str | None,
) -> None:
    """Validate ISO 8601 timestamps and their ordering."""
    parsed = {}

    for name, value in (
        ("start_time", start_time),
        ("end_time", end_time),
    ):
        if value is None:
            continue

        try:
            timestamp = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"{name} must be a valid ISO 8601 timestamp.",
            ) from exc

        if timestamp.tzinfo is None:
            raise HTTPException(
                status_code=422,
                detail=f"{name} must include a timezone.",
            )

        parsed[name] = timestamp

    if (
        "start_time" in parsed
        and "end_time" in parsed
        and parsed["start_time"] > parsed["end_time"]
    ):
        raise HTTPException(
            status_code=422,
            detail="start_time cannot be later than end_time.",
        )


@router.get("/metrics")
def get_monitoring_metrics(
    deployment_id: str | None = None,
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
) -> dict[str, Any]:
    """Retrieve operational prediction metrics."""
    validate_time_range(start_time, end_time)

    try:
        return monitoring.get_prediction_metrics(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring metrics.",
        ) from exc



@router.get("/drift")
def get_drift_metrics(
    deployment_id: str = Query(min_length=1),
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
    limit: int = Query(default=10000, ge=1, le=10000),
) -> dict[str, Any]:
    """Retrieve feature-level data drift metrics for a deployment."""
    validate_time_range(start_time, end_time)

    try:
        return drift.detect_data_drift(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve model drift metrics.",
        ) from exc


@router.get("/performance")
def get_performance_metrics(
    deployment_id: str | None = None,
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
) -> dict[str, Any]:
    """Retrieve model input and output performance statistics."""
    validate_time_range(start_time, end_time)

    try:
        return performance.get_model_performance_metrics(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve model performance metrics.",
        ) from exc



@router.get("/health")
def get_model_health(
    deployment_id: str = Query(min_length=1),
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
    drift_limit: int = Query(default=10000, ge=1, le=10000),
) -> dict[str, Any]:
    """Retrieve deployment health, monitoring metrics, and alerts."""
    validate_time_range(start_time, end_time)

    try:
        return health.get_model_health(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
            drift_limit=drift_limit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve model health.",
        ) from exc


@router.get("/history")
def get_monitoring_history(
    deployment_id: str | None = Query(default=None, min_length=1),
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Retrieve historical model monitoring snapshots."""
    validate_time_range(start_time, end_time)

    try:
        snapshots = monitoring_history.list_monitoring_snapshots(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )

        return {
            "items": snapshots,
            "count": len(snapshots),
            "limit": limit,
            "offset": offset,
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring history.",
        ) from exc


@router.get("/history/{snapshot_id}")
def get_monitoring_history_snapshot(
    snapshot_id: str,
) -> dict[str, Any]:
    """Retrieve one historical monitoring snapshot."""
    try:
        snapshot = monitoring_history.get_monitoring_snapshot(snapshot_id)

        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail="Monitoring snapshot not found.",
            )

        return snapshot
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring snapshot.",
        ) from exc


@router.get("/alerts")
def get_monitoring_alerts(
    deployment_id: str | None = Query(default=None, min_length=1),
    status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Retrieve persisted monitoring alerts with optional filters."""
    try:
        alerts = alert_service.list_alerts(
            deployment_id=deployment_id,
            status=status,
            severity=severity,
            limit=limit,
            offset=offset,
        )

        return {
            "items": alerts,
            "count": len(alerts),
            "limit": limit,
            "offset": offset,
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring alerts.",
        ) from exc


@router.get("/alerts/{alert_id}")
def get_monitoring_alert(
    alert_id: str,
) -> dict[str, Any]:
    """Retrieve one persisted monitoring alert."""
    try:
        alert = alert_service.get_alert(alert_id)

        if alert is None:
            raise HTTPException(
                status_code=404,
                detail="Monitoring alert not found.",
            )

        return alert
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring alert.",
        ) from exc


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_monitoring_alert(
    alert_id: str,
) -> dict[str, Any]:
    """Acknowledge an active monitoring alert."""
    try:
        return alert_service.acknowledge_alert(alert_id)
    except ValueError as exc:
        message = str(exc)
        status_code = (
            404 if "not found" in message.lower()
            else 409 if "resolved" in message.lower()
            else 422
        )
        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to acknowledge monitoring alert.",
        ) from exc

@router.get("/thresholds")
def get_monitoring_thresholds() -> dict[str, Any]:
    """Retrieve the active model monitoring thresholds."""

    return {
        "failure_rate": {
            "warning": health.FAILURE_RATE_WARNING_PERCENT,
            "critical": health.FAILURE_RATE_CRITICAL_PERCENT,
            "unit": "percent",
        },
        "average_latency": {
            "warning": health.AVERAGE_LATENCY_WARNING_MS,
            "critical": health.AVERAGE_LATENCY_CRITICAL_MS,
            "unit": "milliseconds",
        },
        "missing_input_rate": {
            "warning": health.MISSING_RATE_WARNING_PERCENT,
            "critical": health.MISSING_RATE_CRITICAL_PERCENT,
            "unit": "percent",
        },
    }


@router.get("/scheduler/status")
def get_monitoring_scheduler_status() -> dict[str, Any]:
    """Retrieve monitoring scheduler and last-cycle status."""
    try:
        return scheduler.get_scheduler_status()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring scheduler status.",
        ) from exc


@router.post("/scheduler/run")
async def run_monitoring_scheduler_cycle() -> Any:
    """Trigger one monitoring cycle using the existing cycle service."""
    try:
        cycle_result = await scheduler.run_monitoring_cycle(
            reject_if_active=True,
        )
    except scheduler.MonitoringCycleAlreadyRunningError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to execute monitoring cycle.",
        ) from exc

    cycle_status = cycle_result.get("cycle_status")

    if cycle_status == "FAILED":
        raise HTTPException(
            status_code=500,
            detail=cycle_result,
        )

    if cycle_status == "COMPLETED_WITH_ERRORS":
        return JSONResponse(
            status_code=207,
            content=cycle_result,
        )

    if cycle_status != "COMPLETED":
        raise HTTPException(
            status_code=500,
            detail="Monitoring cycle returned an unknown status.",
        )

    return cycle_result


@router.get("/analytics")
def get_monitoring_analytics(
    deployment_id: str | None = Query(default=None, min_length=1),
    start_time: str | None = Query(default=None),
    end_time: str | None = Query(default=None),
) -> dict[str, Any]:
    """Retrieve aggregated historical model monitoring analytics."""
    validate_time_range(start_time, end_time)

    try:
        return monitoring_history.get_monitoring_analytics(
            deployment_id=deployment_id,
            start_time=start_time,
            end_time=end_time,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring analytics.",
        ) from exc

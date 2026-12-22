import asyncio
import logging
import os
from typing import Any

from app.services import (
    ml_alert_service as alerts,
    ml_deployment_runtime as runtime,
    ml_deployment_service as deployments,
    ml_health_service as health,
    ml_monitoring_history_service as history,
)


logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_SECONDS = 60
DEPLOYMENT_BATCH_SIZE = 500

_SCHEDULER_TASK: asyncio.Task | None = None
_STOP_EVENT: asyncio.Event | None = None
_CYCLE_LOCK: asyncio.Lock | None = None
_LAST_CYCLE_RESULT: dict[str, Any] | None = None


class MonitoringCycleAlreadyRunningError(RuntimeError):
    """Raised when an immediate cycle execution cannot acquire the cycle lock."""


def _get_interval_seconds() -> int:
    """Return the configured monitoring interval."""
    raw_value = os.getenv(
        "ML_MONITORING_INTERVAL_SECONDS",
        str(DEFAULT_INTERVAL_SECONDS),
    )

    try:
        interval = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "ML_MONITORING_INTERVAL_SECONDS must be an integer."
        ) from exc

    if interval < 10:
        raise ValueError(
            "ML monitoring interval must be at least 10 seconds."
        )

    return interval


def _list_active_deployments() -> list[dict[str, Any]]:
    """Retrieve every active deployment using bounded pagination."""
    active: list[dict[str, Any]] = []
    offset = 0

    while True:
        batch = deployments.list_deployments(
            limit=DEPLOYMENT_BATCH_SIZE,
            offset=offset,
        )

        if not batch:
            break

        active.extend(
            deployment
            for deployment in batch
            if deployment.get("status") == "ACTIVE"
        )

        if len(batch) < DEPLOYMENT_BATCH_SIZE:
            break

        offset += len(batch)

    return active


async def _evaluate_deployment(
    deployment: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate and persist one loaded deployment."""
    deployment_id = deployment["deployment_id"]

    if not runtime.is_deployment_loaded(deployment_id):
        return {
            "deployment_id": deployment_id,
            "status": "SKIPPED",
            "reason": "Deployment is not loaded in this process.",
        }

    health_result = await asyncio.to_thread(
        health.get_model_health,
        deployment_id,
    )

    result: dict[str, Any] = {
        "deployment_id": deployment_id,
        "health_status": health_result["health_status"],
        "evaluated_at": health_result["evaluated_at"],
    }
    errors: dict[str, str] = {}

    try:
        snapshot = await asyncio.to_thread(
            history.create_monitoring_snapshot,
            health_result,
        )
        result["snapshot_id"] = snapshot["snapshot_id"]
    except Exception as exc:
        logger.exception(
            "Monitoring snapshot persistence failed for deployment %s.",
            deployment_id,
        )
        errors["snapshot"] = str(exc)[:1000]

    try:
        alert_result = await asyncio.to_thread(
            alerts.synchronize_alerts,
            deployment_id,
            health_result["alerts"],
            health_result["evaluated_at"],
        )
        result["alert_result"] = alert_result
    except Exception as exc:
        logger.exception(
            "Alert synchronization failed for deployment %s.",
            deployment_id,
        )
        errors["alerts"] = str(exc)[:1000]

    if errors:
        result["status"] = "PARTIAL"
        result["errors"] = errors
    else:
        result["status"] = "SUCCESS"

    return result


async def _run_monitoring_cycle_locked() -> dict[str, Any]:
    """Execute cycle work while the cycle lock is held."""
    global _LAST_CYCLE_RESULT

    try:
        deployments_result = await asyncio.to_thread(
            _list_active_deployments,
        )
    except Exception as exc:
        logger.exception("Unable to list active monitoring deployments.")
        cycle_result = {
            "cycle_status": "FAILED",
            "total_active_deployments": 0,
            "successful": 0,
            "partial": 0,
            "skipped": 0,
            "failed": 0,
            "results": [],
            "error": str(exc)[:1000],
        }
        _LAST_CYCLE_RESULT = cycle_result
        return cycle_result

    results: list[dict[str, Any]] = []

    for deployment in deployments_result:
        deployment_id = deployment.get(
            "deployment_id",
            "unknown",
        )

        try:
            result = await _evaluate_deployment(deployment)
            results.append(result)

            if result["status"] == "SUCCESS":
                logger.info(
                    "Monitoring completed for deployment %s: %s",
                    deployment_id,
                    result["health_status"],
                )
            elif result["status"] == "SKIPPED":
                logger.info(
                    "Monitoring skipped for deployment %s: %s",
                    deployment_id,
                    result["reason"],
                )
            elif result["status"] == "PARTIAL":
                logger.warning(
                    "Monitoring partially completed for deployment %s: %s",
                    deployment_id,
                    result["errors"],
                )

        except Exception as exc:
            logger.exception(
                "Monitoring failed for deployment %s.",
                deployment_id,
            )

            results.append({
                "deployment_id": deployment_id,
                "status": "FAILED",
                "error": str(exc)[:1000],
            })

    successful = sum(
        result["status"] == "SUCCESS"
        for result in results
    )
    skipped = sum(
        result["status"] == "SKIPPED"
        for result in results
    )
    partial = sum(
        result["status"] == "PARTIAL"
        for result in results
    )
    failed = sum(
        result["status"] == "FAILED"
        for result in results
    )

    cycle_result = {
        "cycle_status": (
            "COMPLETED_WITH_ERRORS"
            if partial or failed
            else "COMPLETED"
        ),
        "total_active_deployments": len(deployments_result),
        "successful": successful,
        "partial": partial,
        "skipped": skipped,
        "failed": failed,
        "results": results,
    }

    _LAST_CYCLE_RESULT = cycle_result

    logger.info(
        "Monitoring cycle completed: %s successful, "
        "%s partial, %s skipped, %s failed.",
        successful,
        partial,
        skipped,
        failed,
    )

    return cycle_result


async def run_monitoring_cycle(
    *,
    reject_if_active: bool = False,
) -> dict[str, Any]:
    """Run a cycle, optionally rejecting instead of waiting for overlap."""
    global _CYCLE_LOCK

    if _CYCLE_LOCK is None:
        _CYCLE_LOCK = asyncio.Lock()

    if reject_if_active and _CYCLE_LOCK.locked():
        raise MonitoringCycleAlreadyRunningError(
            "A monitoring cycle is already in progress."
        )

    await _CYCLE_LOCK.acquire()

    try:
        return await _run_monitoring_cycle_locked()
    finally:
        _CYCLE_LOCK.release()


async def _scheduler_loop() -> None:
    """Run monitoring cycles periodically until shutdown."""
    if _STOP_EVENT is None:
        return

    interval = _get_interval_seconds()

    logger.info(
        "ML monitoring scheduler started with a %s-second interval.",
        interval,
    )

    try:
        while not _STOP_EVENT.is_set():
            try:
                await run_monitoring_cycle()
            except Exception:
                logger.exception(
                    "Unexpected error during monitoring cycle."
                )

            try:
                await asyncio.wait_for(
                    _STOP_EVENT.wait(),
                    timeout=interval,
                )
            except asyncio.TimeoutError:
                pass

    finally:
        logger.info("ML monitoring scheduler stopped.")


async def start_monitoring_scheduler() -> None:
    """Start the monitoring scheduler if it is not already running."""
    global _SCHEDULER_TASK
    global _STOP_EVENT
    global _CYCLE_LOCK

    if (
        _SCHEDULER_TASK is not None
        and not _SCHEDULER_TASK.done()
    ):
        return

    _get_interval_seconds()

    _STOP_EVENT = asyncio.Event()
    _CYCLE_LOCK = asyncio.Lock()

    _SCHEDULER_TASK = asyncio.create_task(
        _scheduler_loop(),
        name="devforge-ml-monitoring-scheduler",
    )

    logger.info(
        "ML monitoring scheduler initialization requested."
    )


async def stop_monitoring_scheduler() -> None:
    """Stop the scheduler and wait for its current cycle to finish."""
    global _SCHEDULER_TASK
    global _STOP_EVENT
    global _CYCLE_LOCK

    if _STOP_EVENT is not None:
        _STOP_EVENT.set()

    if _SCHEDULER_TASK is not None:
        await _SCHEDULER_TASK

    _SCHEDULER_TASK = None
    _STOP_EVENT = None
    _CYCLE_LOCK = None

    logger.info(
        "ML monitoring scheduler shutdown completed."
    )


def get_scheduler_status() -> dict[str, Any]:
    """Return scheduler state and the most recent monitoring cycle."""
    running = (
        _SCHEDULER_TASK is not None
        and not _SCHEDULER_TASK.done()
    )
    cycle_active = is_monitoring_cycle_active()

    return {
        "running": running,
        "cycle_active": cycle_active,
        "interval_seconds": (
            _get_interval_seconds() if running else None
        ),
        "last_cycle": _LAST_CYCLE_RESULT,
    }


def is_monitoring_cycle_active() -> bool:
    """Return whether a monitoring cycle currently holds the cycle lock."""
    return _CYCLE_LOCK is not None and _CYCLE_LOCK.locked()

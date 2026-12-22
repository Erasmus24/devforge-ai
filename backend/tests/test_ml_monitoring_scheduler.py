import asyncio

import pytest

from app.services import ml_monitoring_scheduler as scheduler


@pytest.fixture(autouse=True)
def reset_scheduler_state(monkeypatch):
    monkeypatch.setattr(scheduler, "_SCHEDULER_TASK", None)
    monkeypatch.setattr(scheduler, "_STOP_EVENT", None)
    monkeypatch.setattr(scheduler, "_CYCLE_LOCK", None)
    monkeypatch.setattr(scheduler, "_LAST_CYCLE_RESULT", None)


def test_default_monitoring_interval(monkeypatch):
    monkeypatch.delenv("ML_MONITORING_INTERVAL_SECONDS", raising=False)

    assert scheduler._get_interval_seconds() == 60


def test_custom_monitoring_interval(monkeypatch):
    monkeypatch.setenv("ML_MONITORING_INTERVAL_SECONDS", "120")

    assert scheduler._get_interval_seconds() == 120


@pytest.mark.parametrize("value", ["invalid", "abc", ""])
def test_invalid_monitoring_interval(monkeypatch, value):
    monkeypatch.setenv("ML_MONITORING_INTERVAL_SECONDS", value)

    with pytest.raises(ValueError):
        scheduler._get_interval_seconds()


@pytest.mark.parametrize("value", ["0", "5", "9"])
def test_monitoring_interval_below_minimum(monkeypatch, value):
    monkeypatch.setenv("ML_MONITORING_INTERVAL_SECONDS", value)

    with pytest.raises(ValueError):
        scheduler._get_interval_seconds()


def test_list_active_deployments(monkeypatch):
    monkeypatch.setattr(
        scheduler.deployments,
        "list_deployments",
        lambda limit, offset: [
            {"deployment_id": "deployment-1", "status": "ACTIVE"},
            {"deployment_id": "deployment-2", "status": "STOPPED"},
            {"deployment_id": "deployment-3", "status": "ACTIVE"},
        ],
    )

    result = scheduler._list_active_deployments()

    assert len(result) == 2
    assert [item["deployment_id"] for item in result] == [
        "deployment-1",
        "deployment-3",
    ]


def test_list_active_deployments_uses_pagination(monkeypatch):
    calls = []

    def fake_list_deployments(limit, offset):
        calls.append((limit, offset))

        if offset == 0:
            return [
                {"deployment_id": f"deployment-{index}", "status": "ACTIVE"}
                for index in range(500)
            ]

        if offset == 500:
            return [
                {"deployment_id": "deployment-500", "status": "ACTIVE"}
            ]

        return []

    monkeypatch.setattr(
        scheduler.deployments,
        "list_deployments",
        fake_list_deployments,
    )

    result = scheduler._list_active_deployments()

    assert len(result) == 501
    assert calls == [(500, 0), (500, 500)]


@pytest.mark.asyncio
async def test_monitoring_cycle_with_no_active_deployments(monkeypatch):
    monkeypatch.setattr(
        scheduler,
        "_list_active_deployments",
        lambda: [],
    )

    result = await scheduler.run_monitoring_cycle()

    assert result["cycle_status"] == "COMPLETED"
    assert result["total_active_deployments"] == 0
    assert result["successful"] == 0
    assert result["skipped"] == 0
    assert result["failed"] == 0
    assert result["results"] == []


@pytest.mark.asyncio
async def test_monitoring_cycle_status_when_all_deployments_succeed(monkeypatch):
    monkeypatch.setattr(
        scheduler,
        "_list_active_deployments",
        lambda: [{"deployment_id": "deployment-1"}],
    )

    async def successful_evaluate(deployment):
        return {
            "deployment_id": deployment["deployment_id"],
            "status": "SUCCESS",
            "health_status": "HEALTHY",
        }

    monkeypatch.setattr(
        scheduler,
        "_evaluate_deployment",
        successful_evaluate,
    )

    result = await scheduler.run_monitoring_cycle()

    assert result["cycle_status"] == "COMPLETED"
    assert result["successful"] == 1
    assert result["partial"] == 0
    assert result["failed"] == 0


@pytest.mark.asyncio
async def test_monitoring_cycle_status_when_deployment_is_partial(monkeypatch):
    monkeypatch.setattr(
        scheduler,
        "_list_active_deployments",
        lambda: [{"deployment_id": "deployment-1"}],
    )

    async def partial_evaluate(deployment):
        return {
            "deployment_id": deployment["deployment_id"],
            "status": "PARTIAL",
            "health_status": "HEALTHY",
            "errors": {"alerts": "Alert synchronization failed"},
        }

    monkeypatch.setattr(
        scheduler,
        "_evaluate_deployment",
        partial_evaluate,
    )

    result = await scheduler.run_monitoring_cycle()

    assert result["cycle_status"] == "COMPLETED_WITH_ERRORS"
    assert result["successful"] == 0
    assert result["partial"] == 1
    assert result["failed"] == 0


@pytest.mark.asyncio
async def test_unloaded_deployment_is_skipped(monkeypatch):
    monkeypatch.setattr(
        scheduler.runtime,
        "is_deployment_loaded",
        lambda deployment_id: False,
    )

    result = await scheduler._evaluate_deployment(
        {"deployment_id": "deployment-1"}
    )

    assert result["status"] == "SKIPPED"
    assert result["deployment_id"] == "deployment-1"


@pytest.mark.asyncio
async def test_successful_deployment_monitoring(monkeypatch):
    health_result = {
        "health_status": "HEALTHY",
        "evaluated_at": "2026-12-21T12:00:00+00:00",
        "alerts": [],
    }

    monkeypatch.setattr(
        scheduler.runtime,
        "is_deployment_loaded",
        lambda deployment_id: True,
    )

    monkeypatch.setattr(
        scheduler.health,
        "get_model_health",
        lambda deployment_id: health_result,
    )

    monkeypatch.setattr(
        scheduler.history,
        "create_monitoring_snapshot",
        lambda result: {"snapshot_id": "snapshot-1"},
    )

    monkeypatch.setattr(
        scheduler.alerts,
        "synchronize_alerts",
        lambda deployment_id, alerts, evaluated_at: {
            "created": 0,
            "updated": 0,
            "resolved": 0,
            "active_count": 0,
        },
    )

    result = await scheduler._evaluate_deployment(
        {"deployment_id": "deployment-1"}
    )

    assert result["status"] == "SUCCESS"
    assert result["health_status"] == "HEALTHY"
    assert result["snapshot_id"] == "snapshot-1"
    assert result["deployment_id"] == "deployment-1"


@pytest.mark.asyncio
async def test_alerts_are_not_synchronized_when_health_fails(monkeypatch):
    alert_calls = []

    monkeypatch.setattr(
        scheduler.runtime,
        "is_deployment_loaded",
        lambda deployment_id: True,
    )

    def failing_health(deployment_id):
        raise RuntimeError("Health evaluation failed")

    monkeypatch.setattr(
        scheduler.health,
        "get_model_health",
        failing_health,
    )

    monkeypatch.setattr(
        scheduler.alerts,
        "synchronize_alerts",
        lambda *args: alert_calls.append(args),
    )

    with pytest.raises(RuntimeError, match="Health evaluation failed"):
        await scheduler._evaluate_deployment(
            {"deployment_id": "deployment-1"}
        )

    assert alert_calls == []


@pytest.mark.asyncio
async def test_snapshot_failure_still_synchronizes_alerts(monkeypatch):
    health_result = {
        "health_status": "HEALTHY",
        "evaluated_at": "2026-12-21T12:00:00+00:00",
        "alerts": [],
    }
    alert_calls = []

    monkeypatch.setattr(
        scheduler.runtime,
        "is_deployment_loaded",
        lambda deployment_id: True,
    )
    monkeypatch.setattr(
        scheduler.health,
        "get_model_health",
        lambda deployment_id: health_result,
    )
    monkeypatch.setattr(
        scheduler.history,
        "create_monitoring_snapshot",
        lambda result: (_ for _ in ()).throw(
            RuntimeError("Snapshot persistence failed")
        ),
    )
    monkeypatch.setattr(
        scheduler.alerts,
        "synchronize_alerts",
        lambda deployment_id, alerts, evaluated_at: (
            alert_calls.append(
                (deployment_id, alerts, evaluated_at)
            )
            or {"created": 0, "updated": 0, "resolved": 0}
        ),
    )

    result = await scheduler._evaluate_deployment(
        {"deployment_id": "deployment-1"}
    )

    assert result["status"] == "PARTIAL"
    assert result["errors"]["snapshot"] == "Snapshot persistence failed"
    assert len(alert_calls) == 1


@pytest.mark.asyncio
async def test_alert_failure_preserves_persisted_snapshot(monkeypatch):
    health_result = {
        "health_status": "HEALTHY",
        "evaluated_at": "2026-12-21T12:00:00+00:00",
        "alerts": [],
    }

    monkeypatch.setattr(
        scheduler.runtime,
        "is_deployment_loaded",
        lambda deployment_id: True,
    )
    monkeypatch.setattr(
        scheduler.health,
        "get_model_health",
        lambda deployment_id: health_result,
    )
    monkeypatch.setattr(
        scheduler.history,
        "create_monitoring_snapshot",
        lambda result: {"snapshot_id": "snapshot-1"},
    )
    monkeypatch.setattr(
        scheduler.alerts,
        "synchronize_alerts",
        lambda *args: (_ for _ in ()).throw(
            RuntimeError("Alert synchronization failed")
        ),
    )

    result = await scheduler._evaluate_deployment(
        {"deployment_id": "deployment-1"}
    )

    assert result["status"] == "PARTIAL"
    assert result["snapshot_id"] == "snapshot-1"
    assert result["errors"]["alerts"] == "Alert synchronization failed"


@pytest.mark.asyncio
async def test_monitoring_cycle_records_success_and_skip(monkeypatch):
    deployments = [
        {"deployment_id": "deployment-1"},
        {"deployment_id": "deployment-2"},
    ]

    async def fake_evaluate(deployment):
        if deployment["deployment_id"] == "deployment-1":
            return {
                "deployment_id": "deployment-1",
                "status": "SUCCESS",
                "health_status": "HEALTHY",
            }

        return {
            "deployment_id": "deployment-2",
            "status": "SKIPPED",
            "reason": "Not loaded",
        }

    monkeypatch.setattr(
        scheduler,
        "_list_active_deployments",
        lambda: deployments,
    )

    monkeypatch.setattr(
        scheduler,
        "_evaluate_deployment",
        fake_evaluate,
    )

    result = await scheduler.run_monitoring_cycle()

    assert result["total_active_deployments"] == 2
    assert result["successful"] == 1
    assert result["skipped"] == 1
    assert result["failed"] == 0


@pytest.mark.asyncio
async def test_monitoring_cycle_records_individual_failure(monkeypatch):
    monkeypatch.setattr(
        scheduler,
        "_list_active_deployments",
        lambda: [{"deployment_id": "deployment-1"}],
    )

    async def failing_evaluate(deployment):
        raise RuntimeError("Test monitoring failure")

    monkeypatch.setattr(
        scheduler,
        "_evaluate_deployment",
        failing_evaluate,
    )

    result = await scheduler.run_monitoring_cycle()

    assert result["cycle_status"] == "COMPLETED_WITH_ERRORS"
    assert result["failed"] == 1
    assert result["successful"] == 0
    assert result["results"][0]["status"] == "FAILED"
    assert "Test monitoring failure" in result["results"][0]["error"]


@pytest.mark.asyncio
async def test_monitoring_cycle_records_deployment_listing_failure(monkeypatch):
    def failing_list():
        raise RuntimeError("Deployment listing failed")

    monkeypatch.setattr(
        scheduler,
        "_list_active_deployments",
        failing_list,
    )

    result = await scheduler.run_monitoring_cycle()

    assert result["cycle_status"] == "FAILED"
    assert result["total_active_deployments"] == 0
    assert result["successful"] == 0
    assert result["partial"] == 0
    assert result["skipped"] == 0
    assert result["failed"] == 0
    assert result["results"] == []
    assert result["error"] == "Deployment listing failed"

    status = scheduler.get_scheduler_status()
    assert status["last_cycle"] == result
    assert status["last_cycle"]["cycle_status"] == "FAILED"


@pytest.mark.asyncio
async def test_scheduler_start_and_stop(monkeypatch):
    monkeypatch.setenv("ML_MONITORING_INTERVAL_SECONDS", "60")

    async def fake_cycle():
        return {
            "total_active_deployments": 0,
            "successful": 0,
            "skipped": 0,
            "failed": 0,
            "results": [],
        }

    monkeypatch.setattr(
        scheduler,
        "run_monitoring_cycle",
        fake_cycle,
    )

    await scheduler.start_monitoring_scheduler()

    assert scheduler.get_scheduler_status()["running"] is True
    assert scheduler.get_scheduler_status()["interval_seconds"] == 60

    await scheduler.stop_monitoring_scheduler()

    assert scheduler.get_scheduler_status()["running"] is False


@pytest.mark.asyncio
async def test_start_scheduler_is_idempotent(monkeypatch):
    monkeypatch.setenv("ML_MONITORING_INTERVAL_SECONDS", "60")

    async def fake_cycle():
        await asyncio.sleep(0.01)
        return {}

    monkeypatch.setattr(
        scheduler,
        "run_monitoring_cycle",
        fake_cycle,
    )

    await scheduler.start_monitoring_scheduler()
    original_task = scheduler._SCHEDULER_TASK

    await scheduler.start_monitoring_scheduler()

    assert scheduler._SCHEDULER_TASK is original_task

    await scheduler.stop_monitoring_scheduler()


def test_scheduler_status_before_start():
    status = scheduler.get_scheduler_status()

    assert status["running"] is False
    assert status["cycle_active"] is False
    assert status["interval_seconds"] is None
    assert status["last_cycle"] is None


@pytest.mark.asyncio
async def test_is_monitoring_cycle_active(monkeypatch):
    lock = asyncio.Lock()
    await lock.acquire()
    monkeypatch.setattr(scheduler, "_CYCLE_LOCK", lock)

    assert scheduler.is_monitoring_cycle_active() is True

    lock.release()
    assert scheduler.is_monitoring_cycle_active() is False


@pytest.mark.asyncio
async def test_run_monitoring_cycle_rejects_when_active(monkeypatch):
    lock = asyncio.Lock()
    await lock.acquire()
    monkeypatch.setattr(scheduler, "_CYCLE_LOCK", lock)

    with pytest.raises(
        scheduler.MonitoringCycleAlreadyRunningError,
        match="already in progress",
    ):
        await scheduler.run_monitoring_cycle(reject_if_active=True)

    assert lock.locked() is True

    lock.release()

@pytest.mark.asyncio
async def test_end_to_end_drift_monitoring_persists_snapshot_and_alert(
    tmp_path,
    monkeypatch,
):
    import json
    from datetime import datetime, timezone
    from uuid import uuid4

    import pandas as pd

    from app.services import (
        ml_alert_service as alerts,
        ml_deployment_service as deployments,
        ml_drift_detection_service as drift,
        ml_monitoring_history_service as history,
        ml_prediction_history_service as prediction_history,
        ml_training_service as training,
    )

    deployment_id = "deployment-integration"
    model_id = str(uuid4())

    deployment = {
        "deployment_id": deployment_id,
        "deployment_name": "devforge-model-integration",
        "model_name": "devforge-model",
        "model_version": "1",
        "alias": "champion",
        "status": "ACTIVE",
        "error_message": None,
    }

    database_dir = tmp_path / "model_studio"

    monkeypatch.setattr(deployments, "DATABASE_DIR", database_dir)
    monkeypatch.setattr(
        deployments,
        "DATABASE_PATH",
        database_dir / "deployments.db",
    )
    monkeypatch.setattr(
        drift,
        "MODEL_STORAGE",
        tmp_path / "models",
    )

    baseline_dir = drift.MODEL_STORAGE / model_id
    baseline_dir.mkdir(parents=True)

    baseline = training._build_drift_baseline(
        pd.DataFrame({
            "feature_x": list(range(100)),
        }),
        model_id,
        datetime.now(timezone.utc),
    )

    (baseline_dir / "drift_baseline.json").write_text(
        json.dumps(baseline),
        encoding="utf-8",
    )

    deployments.initialize_deployment_database()
    prediction_history.initialize_prediction_history_database()
    alerts.initialize_alert_database()
    history.initialize_monitoring_history_database()

    monkeypatch.setattr(
        deployments,
        "get_deployment",
        lambda deployment_id: deployment,
    )
    monkeypatch.setattr(
        deployments,
        "list_deployments",
        lambda limit, offset: [deployment],
    )
    monkeypatch.setattr(
        scheduler.runtime,
        "is_deployment_loaded",
        lambda deployment_id: True,
    )
    monkeypatch.setattr(
        drift.tracking,
        "get_model_version_details",
        lambda model_name, version: {
            "run_id": "integration-run-id",
        },
    )
    monkeypatch.setattr(
        drift.tracking,
        "get_training_run_details",
        lambda run_id: {
            "tags": {
                "model_id": model_id,
            },
        },
    )

    for value in range(1000, 1035):
        record = prediction_history.create_prediction_record(
            deployment_id=deployment_id,
            model_name="devforge-model",
            model_version="1",
            input_records=[
                {"feature_x": value},
            ],
        )

        prediction_history.update_prediction_record(
            record["prediction_id"],
            status="SUCCEEDED",
            predictions=[float(value)],
            execution_time_ms=10.0,
        )

    cycle = await scheduler.run_monitoring_cycle()

    assert cycle["total_active_deployments"] == 1
    assert cycle["successful"] == 1
    assert cycle["skipped"] == 0
    assert cycle["failed"] == 0

    deployment_result = cycle["results"][0]

    assert deployment_result["status"] == "SUCCESS"
    assert deployment_result["health_status"] == "CRITICAL"

    snapshot = history.get_monitoring_snapshot(
        deployment_result["snapshot_id"],
    )

    assert snapshot is not None
    assert snapshot["deployment_id"] == deployment_id
    assert snapshot["health_status"] == "CRITICAL"

    snapshot_data = snapshot["snapshot_data"]

    assert (
        snapshot_data["metrics"]["drift"]["overall_drift_level"]
        == "SIGNIFICANT"
    )
    assert any(
        alert["code"] == "SIGNIFICANT_DATA_DRIFT"
        for alert in snapshot_data["alerts"]
    )

    persisted_alerts = alerts.list_alerts(
        deployment_id=deployment_id,
        status="OPEN",
    )

    assert any(
        alert["code"] == "SIGNIFICANT_DATA_DRIFT"
        for alert in persisted_alerts
    )

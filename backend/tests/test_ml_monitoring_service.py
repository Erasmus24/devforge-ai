import pytest

from app.services import ml_deployment_service as deployments
from app.services import ml_prediction_history_service as history
from app.services import ml_monitoring_service as monitoring


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    database_dir = tmp_path / "model_studio"
    database_path = database_dir / "deployments.db"

    monkeypatch.setattr(
        deployments,
        "DATABASE_DIR",
        database_dir,
    )
    monkeypatch.setattr(
        deployments,
        "DATABASE_PATH",
        database_path,
    )

    deployments.initialize_deployment_database()
    history.initialize_prediction_history_database()


def create_prediction(
    *,
    deployment_id="deployment-001",
    status="SUCCEEDED",
    prediction_count=2,
    execution_time_ms=10.0,
    created_at=None,
):
    record = history.create_prediction_record(
        deployment_id=deployment_id,
        model_name="devforge-model",
        model_version="1",
        input_records=[
            {"feature_a": index, "feature_b": index + 1}
            for index in range(prediction_count)
        ],
    )

    if created_at is not None:
        connection = deployments.get_database_connection()
        try:
            connection.execute(
                """
                UPDATE model_prediction_history
                SET created_at = ?
                WHERE prediction_id = ?
                """,
                (created_at, record["prediction_id"]),
            )
            connection.commit()
        finally:
            connection.close()

    if status != "PENDING":
        history.update_prediction_record(
            record["prediction_id"],
            status=status,
            predictions=[1] if status == "SUCCEEDED" else None,
            execution_time_ms=execution_time_ms,
            error_message=(
                "Prediction failed."
                if status == "FAILED"
                else None
            ),
        )

    return record


def test_empty_prediction_metrics():
    result = monitoring.get_prediction_metrics()

    assert result["metrics"]["total_requests"] == 0
    assert result["metrics"]["completed_requests"] == 0
    assert result["metrics"]["success_rate_percent"] == 0
    assert result["metrics"]["failure_rate_percent"] == 0
    assert result["metrics"]["prediction_volume"] == 0
    assert result["metrics"]["average_latency_ms"] is None
    assert result["deployments"] == []


def test_successful_prediction_metrics():
    create_prediction(
        status="SUCCEEDED",
        prediction_count=3,
        execution_time_ms=12.5,
    )

    result = monitoring.get_prediction_metrics()
    metrics = result["metrics"]

    assert metrics["total_requests"] == 1
    assert metrics["completed_requests"] == 1
    assert metrics["successful_requests"] == 1
    assert metrics["failed_requests"] == 0
    assert metrics["success_rate_percent"] == 100
    assert metrics["failure_rate_percent"] == 0
    assert metrics["prediction_volume"] == 3
    assert metrics["average_latency_ms"] == 12.5


def test_failed_prediction_metrics():
    create_prediction(
        status="FAILED",
        execution_time_ms=None,
    )

    metrics = monitoring.get_prediction_metrics()["metrics"]

    assert metrics["failed_requests"] == 1
    assert metrics["failure_rate_percent"] == 100
    assert metrics["success_rate_percent"] == 0
    assert metrics["average_latency_ms"] is None


def test_pending_predictions_are_excluded_from_rates():
    create_prediction(status="PENDING")

    metrics = monitoring.get_prediction_metrics()["metrics"]

    assert metrics["total_requests"] == 1
    assert metrics["pending_requests"] == 1
    assert metrics["completed_requests"] == 0
    assert metrics["success_rate_percent"] == 0
    assert metrics["failure_rate_percent"] == 0


def test_latency_statistics_use_available_samples():
    create_prediction(
        status="SUCCEEDED",
        execution_time_ms=10.0,
    )
    create_prediction(
        status="SUCCEEDED",
        execution_time_ms=30.0,
    )
    create_prediction(
        status="FAILED",
        execution_time_ms=None,
    )

    metrics = monitoring.get_prediction_metrics()["metrics"]

    assert metrics["latency_sample_count"] == 2
    assert metrics["average_latency_ms"] == 20.0
    assert metrics["minimum_latency_ms"] == 10.0
    assert metrics["maximum_latency_ms"] == 30.0


def test_metrics_are_filtered_by_deployment():
    create_prediction(
        deployment_id="deployment-001",
        status="SUCCEEDED",
    )
    create_prediction(
        deployment_id="deployment-002",
        status="FAILED",
    )

    result = monitoring.get_prediction_metrics(
        deployment_id="deployment-001",
    )

    assert result["metrics"]["total_requests"] == 1
    assert result["metrics"]["successful_requests"] == 1
    assert len(result["deployments"]) == 1
    assert (
        result["deployments"][0]["deployment_id"]
        == "deployment-001"
    )


def test_metrics_are_filtered_by_time_range():
    create_prediction(
        status="SUCCEEDED",
        created_at="2026-12-20T08:00:00+00:00",
    )
    create_prediction(
        status="FAILED",
        created_at="2026-12-20T12:00:00+00:00",
    )
    create_prediction(
        status="SUCCEEDED",
        created_at="2026-12-20T18:00:00+00:00",
    )

    result = monitoring.get_prediction_metrics(
        start_time="2026-12-20T10:00:00+00:00",
        end_time="2026-12-20T15:00:00+00:00",
    )

    assert result["metrics"]["total_requests"] == 1
    assert result["metrics"]["failed_requests"] == 1


def test_timestamp_without_timezone_is_rejected():
    with pytest.raises(ValueError, match="must include a timezone"):
        monitoring.get_prediction_metrics(
            start_time="2026-12-20T10:00:00",
        )


def test_invalid_timestamp_is_rejected():
    with pytest.raises(ValueError, match="valid ISO 8601"):
        monitoring.get_prediction_metrics(
            start_time="not-a-date",
        )


def test_start_time_after_end_time_is_rejected():
    with pytest.raises(ValueError, match="cannot be later"):
        monitoring.get_prediction_metrics(
            start_time="2026-12-21T12:00:00+00:00",
            end_time="2026-12-20T12:00:00+00:00",
        )


def test_empty_deployment_id_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        monitoring.get_prediction_metrics(deployment_id="   ")


def test_metrics_include_per_deployment_aggregates():
    create_prediction(
        deployment_id="deployment-001",
        status="SUCCEEDED",
        prediction_count=2,
        execution_time_ms=10,
    )
    create_prediction(
        deployment_id="deployment-001",
        status="SUCCEEDED",
        prediction_count=3,
        execution_time_ms=20,
    )
    create_prediction(
        deployment_id="deployment-002",
        status="FAILED",
        execution_time_ms=None,
    )

    result = monitoring.get_prediction_metrics()

    assert result["metrics"]["total_requests"] == 3
    assert result["metrics"]["prediction_volume"] == 7
    assert len(result["deployments"]) == 2

    first = result["deployments"][0]

    assert first["deployment_id"] == "deployment-001"
    assert first["successful_requests"] == 2
    assert first["average_latency_ms"] == 15.0

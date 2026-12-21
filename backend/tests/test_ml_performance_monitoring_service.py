import pytest

from app.services import ml_deployment_service as deployments
from app.services import ml_prediction_history_service as history
from app.services import ml_performance_monitoring_service as performance


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    database_dir = tmp_path / "model_studio"
    database_path = database_dir / "deployments.db"

    monkeypatch.setattr(deployments, "DATABASE_DIR", database_dir)
    monkeypatch.setattr(deployments, "DATABASE_PATH", database_path)

    deployments.initialize_deployment_database()
    history.initialize_prediction_history_database()


def create_prediction(
    *,
    deployment_id="deployment-001",
    records=None,
    predictions=None,
    status="SUCCEEDED",
    created_at=None,
):
    records = records or [
        {"age": 25, "score": 80.0, "segment": "A"},
        {"age": 35, "score": 90.0, "segment": "B"},
    ]

    record = history.create_prediction_record(
        deployment_id=deployment_id,
        model_name="devforge-model",
        model_version="1",
        input_records=records,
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
            predictions=predictions if status == "SUCCEEDED" else None,
            execution_time_ms=10.0,
            error_message=(
                "Prediction failed."
                if status == "FAILED"
                else None
            ),
        )

    return record


def test_empty_performance_metrics():
    result = performance.get_model_performance_metrics()

    assert result["successful_request_count"] == 0
    assert result["input_statistics"]["record_count"] == 0
    assert result["input_statistics"]["feature_count"] == 0
    assert result["input_statistics"]["features"] == {}
    assert result["output_statistics"]["prediction_count"] == 0
    assert result["deployments"] == []


def test_numeric_input_feature_statistics():
    create_prediction(
        records=[
            {"age": 20},
            {"age": 30},
            {"age": 40},
        ],
        predictions=[0, 1, 1],
    )

    result = performance.get_model_performance_metrics()
    age = result["input_statistics"]["features"]["age"]

    assert age["observed_count"] == 3
    assert age["numeric_count"] == 3
    assert age["mean"] == 30.0
    assert age["minimum"] == 20.0
    assert age["maximum"] == 40.0
    assert age["standard_deviation"] == pytest.approx(8.164966)


def test_categorical_input_feature_distribution():
    create_prediction(
        records=[
            {"segment": "A"},
            {"segment": "B"},
            {"segment": "A"},
            {"segment": "C"},
        ],
        predictions=[1, 0, 1, 0],
    )

    result = performance.get_model_performance_metrics()
    segment = result["input_statistics"]["features"]["segment"]

    assert segment["categorical_count"] == 4
    assert segment["categories"] == {
        "A": 2,
        "B": 1,
        "C": 1,
    }
    assert segment["mean"] is None


def test_missing_input_values_are_counted():
    create_prediction(
        records=[
            {"age": 20, "segment": "A"},
            {"age": None, "segment": "B"},
            {"segment": "A"},
        ],
        predictions=[1, 0, 1],
    )

    result = performance.get_model_performance_metrics()
    age = result["input_statistics"]["features"]["age"]

    assert age["observed_count"] == 1
    assert age["missing_count"] == 2
    assert age["mean"] == 20.0


def test_numeric_prediction_statistics():
    create_prediction(
        records=[{"value": 1}, {"value": 2}, {"value": 3}],
        predictions=[10.0, 20.0, 30.0],
    )

    output = performance.get_model_performance_metrics()[
        "output_statistics"
    ]

    assert output["prediction_count"] == 3
    assert output["numeric_prediction_count"] == 3
    assert output["mean"] == 20.0
    assert output["minimum"] == 10.0
    assert output["maximum"] == 30.0
    assert output["standard_deviation"] == pytest.approx(8.164966)


def test_class_distribution_counts_categorical_predictions():
    create_prediction(
        records=[
            {"value": 1},
            {"value": 2},
            {"value": 3},
            {"value": 4},
        ],
        predictions=["approved", "rejected", "approved", "approved"],
    )

    output = performance.get_model_performance_metrics()[
        "output_statistics"
    ]

    assert output["categorical_prediction_count"] == 4
    assert output["class_distribution"] == {
        "approved": 3,
        "rejected": 1,
    }
    assert output["mean"] is None


def test_failed_and_pending_predictions_are_excluded():
    create_prediction(
        predictions=[1, 1],
        status="SUCCEEDED",
    )
    create_prediction(
        predictions=None,
        status="FAILED",
    )
    create_prediction(
        predictions=None,
        status="PENDING",
    )

    result = performance.get_model_performance_metrics()

    assert result["successful_request_count"] == 1
    assert result["input_statistics"]["record_count"] == 2
    assert result["output_statistics"]["prediction_count"] == 2


def test_metrics_are_filtered_by_deployment():
    create_prediction(
        deployment_id="deployment-001",
        records=[{"value": 10}],
        predictions=[1],
    )
    create_prediction(
        deployment_id="deployment-002",
        records=[{"value": 100}],
        predictions=[0],
    )

    result = performance.get_model_performance_metrics(
        deployment_id="deployment-001",
    )

    assert result["successful_request_count"] == 1
    assert result["input_statistics"]["features"]["value"]["mean"] == 10
    assert len(result["deployments"]) == 1
    assert result["deployments"][0]["deployment_id"] == "deployment-001"


def test_metrics_are_filtered_by_time_range():
    create_prediction(
        records=[{"value": 10}],
        predictions=[0],
        created_at="2026-12-20T08:00:00+00:00",
    )
    create_prediction(
        records=[{"value": 50}],
        predictions=[1],
        created_at="2026-12-20T12:00:00+00:00",
    )
    create_prediction(
        records=[{"value": 90}],
        predictions=[1],
        created_at="2026-12-20T18:00:00+00:00",
    )

    result = performance.get_model_performance_metrics(
        start_time="2026-12-20T10:00:00+00:00",
        end_time="2026-12-20T15:00:00+00:00",
    )

    assert result["successful_request_count"] == 1
    assert result["input_statistics"]["features"]["value"]["mean"] == 50


def test_per_deployment_statistics_are_returned():
    create_prediction(
        deployment_id="deployment-001",
        records=[{"value": 10}],
        predictions=[1],
    )
    create_prediction(
        deployment_id="deployment-002",
        records=[{"value": 30}],
        predictions=[0],
    )

    result = performance.get_model_performance_metrics()

    assert len(result["deployments"]) == 2
    assert result["deployments"][0]["deployment_id"] == "deployment-001"
    assert result["deployments"][0]["input_statistics"]["features"][
        "value"
    ]["mean"] == 10
    assert result["deployments"][1]["input_statistics"]["features"][
        "value"
    ]["mean"] == 30


def test_empty_deployment_id_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        performance.get_model_performance_metrics(deployment_id="   ")


def test_boolean_values_are_treated_as_categorical():
    create_prediction(
        records=[
            {"enabled": True},
            {"enabled": False},
            {"enabled": True},
        ],
        predictions=[1, 0, 1],
    )

    enabled = performance.get_model_performance_metrics()[
        "input_statistics"
    ]["features"]["enabled"]

    assert enabled["numeric_count"] == 0
    assert enabled["categorical_count"] == 3
    assert enabled["categories"] == {
        "True": 2,
        "False": 1,
    }

def test_invalid_start_timestamp_is_rejected():
    with pytest.raises(ValueError, match="valid ISO 8601"):
        performance.get_model_performance_metrics(
            start_time="not-a-date",
        )


def test_timezone_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="must include a timezone"):
        performance.get_model_performance_metrics(
            start_time="2026-12-20T12:00:00",
        )


def test_reversed_time_range_is_rejected():
    with pytest.raises(ValueError, match="cannot be later"):
        performance.get_model_performance_metrics(
            start_time="2026-12-20T15:00:00+00:00",
            end_time="2026-12-20T10:00:00+00:00",
        )


def test_time_range_normalizes_timezone_offsets_to_utc():
    create_prediction(
        records=[{"value": 10}],
        predictions=[0],
        created_at="2026-12-20T10:00:00+00:00",
    )
    create_prediction(
        records=[{"value": 50}],
        predictions=[1],
        created_at="2026-12-20T12:00:00+00:00",
    )
    create_prediction(
        records=[{"value": 90}],
        predictions=[1],
        created_at="2026-12-20T14:00:00+00:00",
    )

    result = performance.get_model_performance_metrics(
        start_time="2026-12-20T12:00:00+01:00",
        end_time="2026-12-20T14:00:00+01:00",
    )

    assert result["successful_request_count"] == 1
    assert result["input_statistics"]["features"]["value"]["mean"] == 50
    assert result["filters"]["start_time"] == "2026-12-20T11:00:00+00:00"
    assert result["filters"]["end_time"] == "2026-12-20T13:00:00+00:00"

import json

import pytest

from app.services import ml_prediction_history_service as history
from app.services import ml_deployment_service as deployments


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


@pytest.fixture
def prediction_record():
    return history.create_prediction_record(
        deployment_id="deployment-test-001",
        model_name="devforge-model",
        model_version="1",
        input_records=[
            {"feature_a": 10, "feature_b": 25},
            {"feature_a": 15, "feature_b": 30},
        ],
    )


def test_create_prediction_record_persists_pending_record(
    prediction_record,
):
    assert prediction_record["deployment_id"] == "deployment-test-001"
    assert prediction_record["model_name"] == "devforge-model"
    assert prediction_record["model_version"] == "1"
    assert prediction_record["status"] == "PENDING"
    assert prediction_record["prediction_count"] == 2
    assert prediction_record["predictions"] is None
    assert len(prediction_record["prediction_id"]) == 36


def test_update_prediction_record_persists_success(
    prediction_record,
):
    result = history.update_prediction_record(
        prediction_record["prediction_id"],
        status="SUCCEEDED",
        predictions=[35, 45],
        execution_time_ms=1.25,
    )

    assert result["status"] == "SUCCEEDED"
    assert result["predictions"] == [35, 45]
    assert result["execution_time_ms"] == 1.25
    assert result["error_message"] is None


def test_update_prediction_record_persists_failure(
    prediction_record,
):
    result = history.update_prediction_record(
        prediction_record["prediction_id"],
        status="FAILED",
        error_message="Model prediction failed.",
    )

    assert result["status"] == "FAILED"
    assert result["predictions"] is None
    assert result["error_message"] == "Model prediction failed."


def test_get_prediction_record_returns_persisted_record(
    prediction_record,
):
    result = history.get_prediction_record(
        prediction_record["prediction_id"]
    )

    assert result is not None
    assert result["prediction_id"] == prediction_record["prediction_id"]
    assert result["input_records"] == prediction_record["input_records"]


def test_get_prediction_record_returns_none_for_unknown_id():
    result = history.get_prediction_record("unknown-prediction")

    assert result is None


def test_list_prediction_history_returns_records(
    prediction_record,
):
    result = history.list_prediction_history()

    assert len(result) == 1
    assert result[0]["prediction_id"] == prediction_record["prediction_id"]


def test_list_prediction_history_filters_by_deployment(
    prediction_record,
):
    history.create_prediction_record(
        deployment_id="deployment-test-002",
        model_name="another-model",
        model_version="2",
        input_records=[{"feature_a": 20}],
    )

    result = history.list_prediction_history(
        deployment_id="deployment-test-001"
    )

    assert len(result) == 1
    assert result[0]["deployment_id"] == "deployment-test-001"


def test_list_prediction_history_supports_pagination():
    for index in range(3):
        history.create_prediction_record(
            deployment_id="deployment-test-001",
            model_name="devforge-model",
            model_version="1",
            input_records=[{"feature_a": index}],
        )

    first_page = history.list_prediction_history(limit=2, offset=0)
    second_page = history.list_prediction_history(limit=2, offset=2)

    assert len(first_page) == 2
    assert len(second_page) == 1


def test_list_prediction_history_rejects_invalid_limit():
    with pytest.raises(ValueError, match="Limit"):
        history.list_prediction_history(limit=0)


def test_list_prediction_history_rejects_negative_offset():
    with pytest.raises(ValueError, match="Offset"):
        history.list_prediction_history(offset=-1)


def test_update_prediction_record_rejects_unknown_id():
    with pytest.raises(ValueError, match="not found"):
        history.update_prediction_record(
            "unknown-prediction",
            status="SUCCEEDED",
            predictions=[10],
        )


def test_update_prediction_record_rejects_invalid_status(
    prediction_record,
):
    with pytest.raises(ValueError, match="SUCCEEDED or FAILED"):
        history.update_prediction_record(
            prediction_record["prediction_id"],
            status="PENDING",
        )


def test_update_prediction_record_rejects_error_on_success(
    prediction_record,
):
    with pytest.raises(ValueError, match="cannot contain an error"):
        history.update_prediction_record(
            prediction_record["prediction_id"],
            status="SUCCEEDED",
            predictions=[10],
            error_message="Unexpected error",
        )


def test_create_prediction_record_rejects_non_json_input():
    with pytest.raises(ValueError):
        history.create_prediction_record(
            deployment_id="deployment-test-001",
            model_name="devforge-model",
            model_version="1",
            input_records=[{"feature_a": float("nan")}],
        )


def test_prediction_record_is_persisted_as_json(
    prediction_record,
):
    connection = deployments.get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT input_records
            FROM model_prediction_history
            WHERE prediction_id = ?
            """,
            (prediction_record["prediction_id"],),
        ).fetchone()

        parsed = json.loads(row["input_records"])

        assert parsed == prediction_record["input_records"]
    finally:
        connection.close()


def test_failed_prediction_discards_supplied_predictions(
    prediction_record,
):
    result = history.update_prediction_record(
        prediction_record["prediction_id"],
        status="FAILED",
        predictions=[100, 200],
        error_message="Inference failed.",
    )

    assert result["status"] == "FAILED"
    assert result["predictions"] is None
    assert result["error_message"] == "Inference failed."


def test_update_prediction_record_truncates_long_error_message(
    prediction_record,
):
    error_message = "E" * 6000

    result = history.update_prediction_record(
        prediction_record["prediction_id"],
        status="FAILED",
        error_message=error_message,
    )

    assert len(result["error_message"]) == 5000
    assert result["error_message"] == error_message[:5000]

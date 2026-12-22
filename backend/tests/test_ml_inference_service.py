import numpy as np
import pytest

from app.services import ml_inference_service as inference


@pytest.fixture(autouse=True)
def mock_prediction_history(monkeypatch):
    class HistoryEvents(list):
        pass

    events = HistoryEvents()
    events.create_calls = []

    def fake_create_prediction_record(
        *,
        deployment_id,
        model_name,
        model_version,
        input_records,
    ):
        events.create_calls.append({
            "deployment_id": deployment_id,
            "model_name": model_name,
            "model_version": model_version,
            "input_records": input_records,
        })

        return {
            "prediction_id": "prediction-test-001",
            "deployment_id": deployment_id,
            "model_name": model_name,
            "model_version": model_version,
            "input_records": input_records,
            "status": "PENDING",
        }

    def fake_update_prediction_record(
        prediction_id,
        *,
        status,
        predictions=None,
        execution_time_ms=None,
        error_message=None,
    ):
        event = {
            "prediction_id": prediction_id,
            "status": status,
            "predictions": predictions,
            "execution_time_ms": execution_time_ms,
            "error_message": error_message,
        }
        events.append(event)
        return event

    monkeypatch.setattr(
        inference.history,
        "create_prediction_record",
        fake_create_prediction_record,
    )
    monkeypatch.setattr(
        inference.history,
        "update_prediction_record",
        fake_update_prediction_record,
    )

    return events


@pytest.fixture
def active_deployment(monkeypatch):
    deployment = {
        "deployment_id": "deployment-test-001",
        "deployment_name": "devforge-model-v1",
        "model_name": "devforge-model",
        "model_version": "1",
        "alias": None,
        "status": "ACTIVE",
    }

    class FakeModel:
        def predict(self, frame):
            assert list(frame.columns) == [
                "feature_a",
                "feature_b",
            ]
            return np.array([35, 45])

    monkeypatch.setattr(
        inference.deployments,
        "get_deployment",
        lambda deployment_id: deployment,
    )

    monkeypatch.setattr(
        inference.runtime,
        "get_loaded_model",
        lambda deployment_id: FakeModel(),
    )

    return deployment


def test_predict_returns_structured_predictions(active_deployment, mock_prediction_history):
    result = inference.predict(
        "deployment-test-001",
        [
            {"feature_a": 10, "feature_b": 25},
            {"feature_a": 15, "feature_b": 30},
        ],
    )

    assert result["prediction_id"] == "prediction-test-001"
    assert result["deployment_id"] == "deployment-test-001"
    assert result["model_name"] == "devforge-model"
    assert result["model_version"] == "1"
    assert result["prediction_count"] == 2
    assert result["predictions"] == [35, 45]
    assert result["execution_time_ms"] >= 0

    assert len(mock_prediction_history.create_calls) == 1
    assert mock_prediction_history.create_calls[0] == {
        "deployment_id": "deployment-test-001",
        "model_name": "devforge-model",
        "model_version": "1",
        "input_records": [
            {"feature_a": 10, "feature_b": 25},
            {"feature_a": 15, "feature_b": 30},
        ],
    }

    assert len(mock_prediction_history) == 1
    success_event = mock_prediction_history[0]

    assert success_event["status"] == "SUCCEEDED"
    assert success_event["predictions"] == result["predictions"]
    assert success_event["execution_time_ms"] == (
        result["execution_time_ms"]
    )
    assert success_event["prediction_id"] == result["prediction_id"]


def test_predict_rejects_missing_deployment(monkeypatch, mock_prediction_history):
    monkeypatch.setattr(
        inference.deployments,
        "get_deployment",
        lambda deployment_id: None,
    )

    with pytest.raises(ValueError, match="Deployment not found"):
        inference.predict("unknown", [{"feature_a": 10}])

    assert len(mock_prediction_history) == 1
    assert mock_prediction_history[0]["status"] == "FAILED"
    assert mock_prediction_history[0]["error_message"] == (
        "Deployment not found."
    )


def test_predict_rejects_inactive_deployment(monkeypatch):
    deployment = {
        "deployment_id": "deployment-test-001",
        "model_name": "devforge-model",
        "model_version": "1",
        "status": "STOPPED",
    }

    monkeypatch.setattr(
        inference.deployments,
        "get_deployment",
        lambda deployment_id: deployment,
    )

    with pytest.raises(ValueError, match="not active"):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": 10}],
        )


def test_predict_rejects_empty_records(active_deployment):
    with pytest.raises(ValueError, match="At least one"):
        inference.predict("deployment-test-001", [])


def test_predict_rejects_inconsistent_features(active_deployment):
    records = [
        {"feature_a": 10},
        {"feature_b": 20},
    ]

    with pytest.raises(ValueError, match="identical features"):
        inference.predict("deployment-test-001", records)


def test_predict_rejects_nested_feature_values(active_deployment):
    with pytest.raises(ValueError, match="scalar value"):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": {"nested": 10}}],
        )


def test_predict_rejects_non_finite_input(active_deployment):
    with pytest.raises(ValueError, match="finite number"):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": float("nan")}],
        )


def test_predict_rejects_more_than_1000_records(active_deployment):
    records = [
        {"feature_a": index}
        for index in range(1001)
    ]

    with pytest.raises(ValueError, match="maximum of 1000"):
        inference.predict("deployment-test-001", records)


def test_json_safe_converts_numpy_values():
    result = inference._to_json_safe(
        np.array([10, 20, 30])
    )

    assert result == [10, 20, 30]


def test_json_safe_converts_non_finite_predictions():
    result = inference._to_json_safe(
        [float("nan"), float("inf"), 10.0]
    )

    assert result == [None, None, 10.0]

def test_predict_marks_history_failed_when_model_raises(
    active_deployment,
    monkeypatch,
    mock_prediction_history,
):
    class FailingModel:
        def predict(self, frame):
            raise RuntimeError("Model prediction failed.")

    monkeypatch.setattr(
        inference.runtime,
        "get_loaded_model",
        lambda deployment_id: FailingModel(),
    )

    with pytest.raises(
        RuntimeError,
        match="Model prediction failed",
    ):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": 10, "feature_b": 25}],
        )

    assert len(mock_prediction_history) == 1
    assert mock_prediction_history[0]["status"] == "FAILED"
    assert mock_prediction_history[0]["error_message"] == (
        "Model prediction failed."
    )

def test_predict_marks_history_failed_for_unsupported_output(
    active_deployment,
    monkeypatch,
    mock_prediction_history,
):
    class UnsupportedOutputModel:
        def predict(self, frame):
            return {1, 2, 3}

    monkeypatch.setattr(
        inference.runtime,
        "get_loaded_model",
        lambda deployment_id: UnsupportedOutputModel(),
    )

    with pytest.raises(
        ValueError,
        match="Unsupported prediction output type: set",
    ):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": 10, "feature_b": 25}],
        )

    assert len(mock_prediction_history) == 1
    assert mock_prediction_history[0]["status"] == "FAILED"
    assert "Unsupported prediction output type: set" in (
        mock_prediction_history[0]["error_message"]
    )

@pytest.mark.parametrize(
    "value",
    [
        np.float64(float("nan")),
        np.float32(float("inf")),
        np.float64(float("-inf")),
    ],
)
def test_predict_rejects_non_finite_numpy_input(
    active_deployment,
    value,
):
    with pytest.raises(ValueError, match="finite number"):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": value}],
        )

def test_predict_preserves_success_history_update_error(
    active_deployment,
    monkeypatch,
):
    update_attempts = []

    def failing_update(
        prediction_id,
        *,
        status,
        predictions=None,
        execution_time_ms=None,
        error_message=None,
    ):
        update_attempts.append(status)

        if status == "SUCCEEDED":
            raise RuntimeError("History success update failed.")

        return {"status": status}

    monkeypatch.setattr(
        inference.history,
        "update_prediction_record",
        failing_update,
    )

    with pytest.raises(
        RuntimeError,
        match="History success update failed",
    ):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": 10, "feature_b": 25}],
        )

    assert update_attempts == ["SUCCEEDED", "FAILED"]

def test_predict_preserves_original_error_when_failure_history_update_also_fails(
    active_deployment,
    monkeypatch,
):
    update_attempts = []

    def failing_update(
        prediction_id,
        *,
        status,
        predictions=None,
        execution_time_ms=None,
        error_message=None,
    ):
        update_attempts.append(status)

        if status == "SUCCEEDED":
            raise RuntimeError("Original success update error.")

        raise RuntimeError("Secondary failure update error.")

    monkeypatch.setattr(
        inference.history,
        "update_prediction_record",
        failing_update,
    )

    with pytest.raises(
        RuntimeError,
        match="Original success update error",
    ):
        inference.predict(
            "deployment-test-001",
            [{"feature_a": 10, "feature_b": 25}],
        )

    assert update_attempts == ["SUCCEEDED", "FAILED"]

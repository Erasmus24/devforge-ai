import numpy as np
import pytest

from app.services import ml_inference_service as inference


@pytest.fixture(autouse=True)
def mock_prediction_history(monkeypatch):
    events = []

    def fake_create_prediction_record(
        *,
        deployment_id,
        model_name,
        model_version,
        input_records,
    ):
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

    assert len(mock_prediction_history) == 1
    assert mock_prediction_history[0]["status"] == "SUCCEEDED"
    assert mock_prediction_history[0]["predictions"] == [35, 45]
    assert mock_prediction_history[0]["prediction_id"] == (
        "prediction-test-001"
    )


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

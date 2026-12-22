import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import ml_deployments


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        "app.main.ensure_mlflow_storage",
        lambda: None,
    )
    monkeypatch.setattr(
        "app.main.initialize_deployment_database",
        lambda: None,
    )
    monkeypatch.setattr(
        "app.main.initialize_prediction_history_database",
        lambda: None,
    )
    monkeypatch.setattr(
        "app.main.restore_active_deployments",
        lambda: {"restored": 0, "failed": 0},
    )

    with TestClient(app) as test_client:
        yield test_client


def test_predict_endpoint_returns_predictions(client, monkeypatch):
    expected = {
        "prediction_id": "prediction-test-001",
        "deployment_id": "deployment-test-001",
        "model_name": "devforge-model",
        "model_version": "1",
        "prediction_count": 2,
        "predictions": [35, 45],
        "execution_time_ms": 1.25,
    }

    def fake_predict(deployment_id, records):
        assert deployment_id == "deployment-test-001"
        assert len(records) == 2
        return expected

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        fake_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={
            "records": [
                {"feature_a": 10, "feature_b": 25},
                {"feature_a": 15, "feature_b": 30},
            ]
        },
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_predict_endpoint_returns_404_for_missing_deployment(
    client,
    monkeypatch,
):
    def fake_predict(deployment_id, records):
        raise ValueError("Deployment not found.")

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        fake_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/unknown/predict",
        json={"records": [{"feature_a": 10}]},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Deployment not found."


def test_predict_endpoint_rejects_inactive_deployment(
    client,
    monkeypatch,
):
    def fake_predict(deployment_id, records):
        raise ValueError("Deployment is not active.")

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        fake_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={"records": [{"feature_a": 10}]},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Deployment is not active."


def test_predict_endpoint_rejects_empty_records(client, monkeypatch):
    def unexpected_predict(deployment_id, records):
        pytest.fail("Inference should not run for an empty batch.")

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        unexpected_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={"records": []},
    )

    assert response.status_code == 422


def test_predict_endpoint_rejects_more_than_1000_records(client):
    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={
            "records": [
                {"feature_a": index}
                for index in range(1001)
            ]
        },
    )

    assert response.status_code == 422


def test_predict_endpoint_handles_model_errors(client, monkeypatch):
    def fake_predict(deployment_id, records):
        raise RuntimeError("Internal model failure.")

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        fake_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={"records": [{"feature_a": 10}]},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to complete the deployment operation."
    )


@pytest.mark.parametrize(
    "records",
    [
        [[]],
        [None],
        "invalid",
    ],
)
def test_predict_endpoint_rejects_invalid_record_structures(
    client,
    monkeypatch,
    records,
):
    def unexpected_predict(deployment_id, records):
        pytest.fail("Inference should not run for malformed request data.")

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        unexpected_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={"records": records},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error_message",
    [
        "Prediction record 0 must be a non-empty object.",
        "Feature 'feature_a' must contain a scalar value.",
        "All prediction records must contain identical features.",
    ],
)
def test_predict_endpoint_maps_validation_errors_to_400(
    client,
    monkeypatch,
    error_message,
):
    def fake_predict(deployment_id, records):
        raise ValueError(error_message)

    monkeypatch.setattr(
        ml_deployments.inference,
        "predict",
        fake_predict,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/deployment-test-001/predict",
        json={"records": [{"feature_a": 10}]},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == error_message

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import ml_training as training_api
from app.services.dataset_service import DatasetError


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def training_payload():
    return {
        "dataset_id": "test-dataset-001",
        "task": "classification",
        "algorithm": "random_forest",
        "target_column": "churn",
        "test_size": 0.2,
        "random_state": 42,
        "model_name": "customer-churn-model",
    }


def test_training_endpoint_success(
    client,
    monkeypatch,
    training_payload,
):
    expected_response = {
        "model_id": "model-test-001",
        "model_name": "customer-churn-model",
        "task": "classification",
        "algorithm": "random_forest",
        "target_column": "churn",
        "train_rows": 48,
        "test_rows": 12,
        "feature_columns": ["age", "income"],
        "metrics": {
            "accuracy": 0.92,
            "precision": 0.91,
            "recall": 0.92,
            "f1_score": 0.91,
        },
        "artifact_filename": "model.joblib",
        "created_at": datetime.now(timezone.utc),
        "message": "Model trained successfully.",
    }

    calls = []

    def mock_train_model(request):
        calls.append(request)
        return expected_response

    monkeypatch.setattr(
        training_api,
        "train_model",
        mock_train_model,
    )

    response = client.post(
        "/api/ai/model-studio/training/execute",
        json=training_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_id"] == "model-test-001"
    assert data["task"] == "classification"
    assert data["algorithm"] == "random_forest"
    assert data["train_rows"] == 48
    assert data["test_rows"] == 12
    assert data["metrics"]["accuracy"] == 0.92
    assert len(calls) == 1


def test_training_endpoint_dataset_not_found(
    client,
    monkeypatch,
    training_payload,
):
    def mock_train_model(request):
        raise DatasetError("Dataset not found.")

    monkeypatch.setattr(
        training_api,
        "train_model",
        mock_train_model,
    )

    response = client.post(
        "/api/ai/model-studio/training/execute",
        json=training_payload,
    )

    assert response.status_code == 404
    assert "Dataset not found" in response.json()["detail"]


def test_training_endpoint_invalid_dataset(
    client,
    monkeypatch,
    training_payload,
):
    def mock_train_model(request):
        raise DatasetError("Invalid dataset format.")

    monkeypatch.setattr(
        training_api,
        "train_model",
        mock_train_model,
    )

    response = client.post(
        "/api/ai/model-studio/training/execute",
        json=training_payload,
    )

    assert response.status_code == 400
    assert "Invalid dataset format" in response.json()["detail"]


def test_training_endpoint_unexpected_error(
    client,
    monkeypatch,
    training_payload,
):
    def mock_train_model(request):
        raise RuntimeError("Internal training failure.")

    monkeypatch.setattr(
        training_api,
        "train_model",
        mock_train_model,
    )

    response = client.post(
        "/api/ai/model-studio/training/execute",
        json=training_payload,
    )

    assert response.status_code == 500
    assert "unexpected model training error" in (
        response.json()["detail"].lower()
    )


def test_training_endpoint_rejects_invalid_algorithm(
    client,
    training_payload,
):
    training_payload["algorithm"] = "linear_regression"

    response = client.post(
        "/api/ai/model-studio/training/execute",
        json=training_payload,
    )

    assert response.status_code == 422


def test_training_endpoint_rejects_missing_target(
    client,
    training_payload,
):
    training_payload.pop("target_column")

    response = client.post(
        "/api/ai/model-studio/training/execute",
        json=training_payload,
    )

    assert response.status_code == 422

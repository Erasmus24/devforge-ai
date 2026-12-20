import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import mlflow_tracking


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        "app.main.ensure_mlflow_storage",
        lambda: None,
    )

    with TestClient(app) as test_client:
        yield test_client


def test_list_experiments(client, monkeypatch):
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_experiments",
        lambda: [
            {
                "experiment_id": "1",
                "name": "DevForge Model Studio",
                "lifecycle_stage": "active",
            }
        ],
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/experiments"
    )

    assert response.status_code == 200
    assert response.json()[0]["experiment_id"] == "1"


def test_list_experiment_runs(client, monkeypatch):
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_experiments",
        lambda: [
            {"experiment_id": "1", "name": "DevForge Model Studio"}
        ],
    )

    def mock_runs(experiment_id, max_results=100):
        assert experiment_id == "1"
        assert max_results == 25
        return [{"run_id": "test-run-001", "status": "FINISHED"}]

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_experiment_runs",
        mock_runs,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/experiments/1/runs?max_results=25"
    )

    assert response.status_code == 200
    assert response.json()[0]["run_id"] == "test-run-001"


def test_unknown_experiment_returns_404(client, monkeypatch):
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_experiments",
        lambda: [],
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/experiments/unknown/runs"
    )

    assert response.status_code == 404


@pytest.mark.parametrize("max_results", [0, 501])
def test_invalid_max_results_returns_422(client, max_results):
    response = client.get(
        f"/api/ai/model-studio/mlflow/experiments/1/runs?max_results={max_results}"
    )

    assert response.status_code == 422


def test_list_registered_models(client, monkeypatch):
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_registered_models",
        lambda: [{"name": "devforge-model", "latest_versions": []}],
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/models"
    )

    assert response.status_code == 200
    assert response.json()[0]["name"] == "devforge-model"


def test_list_model_versions(client, monkeypatch):
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_registered_models",
        lambda: [{"name": "devforge-model"}],
    )

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_model_versions",
        lambda model_name: [
            {"name": model_name, "version": 1, "status": "READY"}
        ],
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/models/devforge-model/versions"
    )

    assert response.status_code == 200
    assert response.json()[0]["version"] == 1


def test_unknown_model_returns_404(client, monkeypatch):
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_registered_models",
        lambda: [],
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/models/unknown/versions"
    )

    assert response.status_code == 404


def test_experiment_service_failure_returns_500(client, monkeypatch):
    def raise_error():
        raise RuntimeError("Internal tracking failure")

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "list_experiments",
        raise_error,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/experiments"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve MLflow experiments."
    )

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

# ---------------------------------------------------------------------------
# Model registry lifecycle API tests
# ---------------------------------------------------------------------------

def test_model_registry_lifecycle_endpoints(client, monkeypatch):
    model_name = "devforge-test-model"
    version = "2"

    model_details = {
        "name": model_name,
        "description": "Test model",
        "aliases": {"candidate": version, "champion": "1"},
        "tags": {"environment": "test"},
        "versions": [],
    }

    version_details = {
        "name": model_name,
        "version": version,
        "status": "READY",
        "description": "Candidate version",
        "aliases": ["candidate"],
        "tags": {"approval": "pending"},
    }

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_registered_model_details",
        lambda name: model_details,
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_model_version_details",
        lambda name, ver: version_details,
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "set_model_alias",
        lambda name, alias, ver: {
            "model_name": name,
            "alias": alias,
            "version": ver,
            "status": "assigned",
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "delete_model_alias",
        lambda name, alias: {
            "model_name": name,
            "alias": alias,
            "status": "deleted",
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "update_model_description",
        lambda name, description: {
            "name": name,
            "description": description,
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "update_model_version_description",
        lambda name, ver, description: {
            "name": name,
            "version": ver,
            "description": description,
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "set_model_tag",
        lambda name, key, value: {
            "model_name": name,
            "key": key,
            "value": value,
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "delete_model_tag",
        lambda name, key: {
            "model_name": name,
            "key": key,
            "status": "deleted",
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "set_model_version_tag",
        lambda name, ver, key, value: {
            "model_name": name,
            "version": ver,
            "key": key,
            "value": value,
        },
    )
    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "delete_model_version_tag",
        lambda name, ver, key: {
            "model_name": name,
            "version": ver,
            "key": key,
            "status": "deleted",
        },
    )

    base = "/api/ai/model-studio/mlflow/models"

    # Retrieve registered model details.
    response = client.get(f"{base}/{model_name}/details")
    assert response.status_code == 200
    assert response.json()["name"] == model_name

    # Retrieve a specific model version.
    response = client.get(f"{base}/{model_name}/versions/{version}")
    assert response.status_code == 200
    assert response.json()["version"] == version

    # Assign candidate alias.
    response = client.put(
        f"{base}/{model_name}/aliases/candidate",
        json={"version": version},
    )
    assert response.status_code == 200
    assert response.json()["alias"] == "candidate"

    # Assign champion alias.
    response = client.put(
        f"{base}/{model_name}/aliases/champion",
        json={"version": version},
    )
    assert response.status_code == 200
    assert response.json()["alias"] == "champion"

    # Delete candidate alias.
    response = client.delete(
        f"{base}/{model_name}/aliases/candidate"
    )
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"

    # Update model description.
    response = client.patch(
        f"{base}/{model_name}/description",
        json={"description": "Updated model documentation"},
    )
    assert response.status_code == 200
    assert response.json()["description"] == "Updated model documentation"

    # Update version description.
    response = client.patch(
        f"{base}/{model_name}/versions/{version}/description",
        json={"description": "Updated version documentation"},
    )
    assert response.status_code == 200
    assert response.json()["description"] == "Updated version documentation"

    # Set and delete model tag.
    response = client.put(
        f"{base}/{model_name}/tags",
        json={"key": "environment", "value": "test"},
    )
    assert response.status_code == 200
    assert response.json()["value"] == "test"

    response = client.delete(
        f"{base}/{model_name}/tags/environment"
    )
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"

    # Set and delete model version tag.
    response = client.put(
        f"{base}/{model_name}/versions/{version}/tags",
        json={"key": "approval", "value": "pending"},
    )
    assert response.status_code == 200
    assert response.json()["value"] == "pending"

    response = client.delete(
        f"{base}/{model_name}/versions/{version}/tags/approval"
    )
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"


def test_model_registry_lifecycle_validation(client, monkeypatch):
    base = "/api/ai/model-studio/mlflow/models/devforge-test-model"

    # Unsupported aliases are rejected by FastAPI path validation.
    response = client.put(
        f"{base}/aliases/production",
        json={"version": "1"},
    )
    assert response.status_code == 422

    # Empty version values are rejected.
    response = client.put(
        f"{base}/aliases/candidate",
        json={"version": ""},
    )
    assert response.status_code == 422

    # Empty tag keys are rejected.
    response = client.put(
        f"{base}/tags",
        json={"key": "", "value": "test"},
    )
    assert response.status_code == 422

    # Service-level validation errors become HTTP 400.
    def raise_validation_error(*args, **kwargs):
        raise ValueError("Model version is not READY.")

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "set_model_alias",
        raise_validation_error,
    )

    response = client.put(
        f"{base}/aliases/champion",
        json={"version": "1"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Model version is not READY."


def test_model_registry_lifecycle_unexpected_error_returns_500(
    client,
    monkeypatch,
):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Internal registry failure")

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_registered_model_details",
        raise_error,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/models/devforge-test-model/details"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to complete the MLflow lifecycle operation."
    )


# ---------------------------------------------------------------------------
# MLflow training run details API tests
# ---------------------------------------------------------------------------

def test_get_training_run_details(client, monkeypatch):
    expected = {
        "run_id": "test-run-001",
        "experiment_id": "1",
        "status": "FINISHED",
        "start_time": 1766000000000,
        "end_time": 1766000010000,
        "artifact_uri": "file:///mlruns/1/test-run-001/artifacts",
        "params": {"model_type": "random_forest"},
        "metrics": {"accuracy": 0.95},
        "tags": {"environment": "test"},
    }

    def mock_get_run(run_id):
        assert run_id == "test-run-001"
        return expected

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_training_run_details",
        mock_get_run,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/runs/test-run-001"
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_get_training_run_details_invalid_id_returns_400(
    client,
    monkeypatch,
):
    def raise_validation_error(run_id):
        raise ValueError("Run ID must be a non-empty string.")

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_training_run_details",
        raise_validation_error,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/runs/invalid"
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Run ID must be a non-empty string."
    )


def test_get_training_run_details_missing_run_returns_404(
    client,
    monkeypatch,
):
    from mlflow.exceptions import MlflowException, RESOURCE_DOES_NOT_EXIST

    def raise_missing_run(run_id):
        raise MlflowException(
            "Run not found",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_training_run_details",
        raise_missing_run,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/runs/missing-run"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Requested MLflow resource was not found."
    )


def test_get_training_run_details_unexpected_error_returns_500(
    client,
    monkeypatch,
):
    def raise_error(run_id):
        raise RuntimeError("Internal tracking failure")

    monkeypatch.setattr(
        mlflow_tracking.tracking,
        "get_training_run_details",
        raise_error,
    )

    response = client.get(
        "/api/ai/model-studio/mlflow/runs/test-run-001"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to complete the MLflow lifecycle operation."
    )

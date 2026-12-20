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
        "app.main.restore_active_deployments",
        lambda: {"restored": 0, "failed": 0},
    )

    with TestClient(app) as test_client:
        yield test_client


def sample_deployment():
    return {
        "deployment_id": "deployment-test-001",
        "deployment_name": "devforge-model-v1",
        "model_name": "devforge-model",
        "model_version": "1",
        "alias": None,
        "status": "STOPPED",
        "error_message": None,
        "created_at": "2026-12-20T10:00:00+00:00",
        "updated_at": "2026-12-20T10:00:00+00:00",
    }


def test_create_deployment(client, monkeypatch):
    expected = sample_deployment()

    def mock_create(**kwargs):
        assert kwargs["model_name"] == "devforge-model"
        assert kwargs["model_version"] == "1"
        return expected

    monkeypatch.setattr(
        ml_deployments.deployments,
        "create_deployment",
        mock_create,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/",
        json={
            "model_name": "devforge-model",
            "model_version": "1",
        },
    )

    assert response.status_code == 201
    assert response.json()["deployment_id"] == expected["deployment_id"]


def test_create_deployment_invalid_request_returns_422(client):
    response = client.post(
        "/api/ai/model-studio/deployments/",
        json={
            "model_name": "",
            "model_version": "1",
        },
    )

    assert response.status_code == 422


def test_create_deployment_invalid_alias_returns_422(client):
    response = client.post(
        "/api/ai/model-studio/deployments/",
        json={
            "model_name": "devforge-model",
            "model_version": "1",
            "alias": "production",
        },
    )

    assert response.status_code == 422


def test_create_deployment_service_validation_returns_400(
    client, monkeypatch
):
    def raise_error(**kwargs):
        raise ValueError("Model version is not ready.")

    monkeypatch.setattr(
        ml_deployments.deployments,
        "create_deployment",
        raise_error,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/",
        json={
            "model_name": "devforge-model",
            "model_version": "1",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Model version is not ready."


def test_create_deployment_unexpected_error_returns_500(
    client, monkeypatch
):
    def raise_error(**kwargs):
        raise RuntimeError("Internal error")

    monkeypatch.setattr(
        ml_deployments.deployments,
        "create_deployment",
        raise_error,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/",
        json={
            "model_name": "devforge-model",
            "model_version": "1",
        },
    )

    assert response.status_code == 500


def test_list_deployments(client, monkeypatch):
    expected = [sample_deployment()]

    def mock_list(limit=100, offset=0):
        assert limit == 25
        assert offset == 5
        return expected

    monkeypatch.setattr(
        ml_deployments.deployments,
        "list_deployments",
        mock_list,
    )

    response = client.get(
        "/api/ai/model-studio/deployments/?limit=25&offset=5"
    )

    assert response.status_code == 200
    assert response.json()[0]["deployment_id"] == (
        "deployment-test-001"
    )


@pytest.mark.parametrize(
    "query",
    [
        "?limit=0",
        "?limit=501",
        "?offset=-1",
    ],
)
def test_invalid_deployment_pagination_returns_422(client, query):
    response = client.get(
        f"/api/ai/model-studio/deployments/{query}"
    )

    assert response.status_code == 422


def test_get_deployment(client, monkeypatch):
    expected = sample_deployment()

    monkeypatch.setattr(
        ml_deployments.deployments,
        "get_deployment",
        lambda deployment_id: expected,
    )

    response = client.get(
        "/api/ai/model-studio/deployments/deployment-test-001"
    )

    assert response.status_code == 200
    assert response.json()["model_name"] == "devforge-model"


def test_get_missing_deployment_returns_404(client, monkeypatch):
    monkeypatch.setattr(
        ml_deployments.deployments,
        "get_deployment",
        lambda deployment_id: None,
    )

    response = client.get(
        "/api/ai/model-studio/deployments/unknown"
    )

    assert response.status_code == 404


def test_update_deployment_status(client, monkeypatch):
    expected = sample_deployment()
    expected["status"] = "FAILED"
    expected["error_message"] = "Test failure"

    def mock_update(deployment_id, status, error_message=None):
        assert deployment_id == "deployment-test-001"
        assert status == "FAILED"
        return expected

    monkeypatch.setattr(
        ml_deployments.deployments,
        "update_deployment_status",
        mock_update,
    )

    response = client.patch(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001/status",
        json={
            "status": "FAILED",
            "error_message": "Test failure",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "FAILED"


def test_update_invalid_status_returns_422(client):
    response = client.patch(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001/status",
        json={"status": "RUNNING"},
    )

    assert response.status_code == 422


def test_update_missing_deployment_returns_404(client, monkeypatch):
    def raise_error(*args, **kwargs):
        raise ValueError("Deployment not found.")

    monkeypatch.setattr(
        ml_deployments.deployments,
        "update_deployment_status",
        raise_error,
    )

    response = client.patch(
        "/api/ai/model-studio/deployments/"
        "unknown/status",
        json={"status": "STOPPED"},
    )

    assert response.status_code == 404


def test_delete_deployment(client, monkeypatch):
    monkeypatch.setattr(
        ml_deployments.deployments,
        "delete_deployment",
        lambda deployment_id: True,
    )

    response = client.delete(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001"
    )

    assert response.status_code == 200


def test_delete_active_deployment_returns_400(client, monkeypatch):
    def raise_error(deployment_id):
        raise ValueError(
            "Active deployments cannot be deleted."
        )

    monkeypatch.setattr(
        ml_deployments.deployments,
        "delete_deployment",
        raise_error,
    )

    response = client.delete(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001"
    )

    assert response.status_code == 400


def test_delete_missing_deployment_returns_404(client, monkeypatch):
    def raise_error(deployment_id):
        raise ValueError("Deployment not found.")

    monkeypatch.setattr(
        ml_deployments.deployments,
        "delete_deployment",
        raise_error,
    )

    response = client.delete(
        "/api/ai/model-studio/deployments/unknown"
    )

    assert response.status_code == 404

def test_activate_deployment(client, monkeypatch):
    expected = sample_deployment()
    expected["status"] = "ACTIVE"

    monkeypatch.setattr(
        ml_deployments.runtime,
        "activate_deployment",
        lambda deployment_id: expected,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001/activate"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ACTIVE"


def test_activate_missing_deployment_returns_404(
    client,
    monkeypatch,
):
    def raise_error(deployment_id):
        raise ValueError("Deployment not found.")

    monkeypatch.setattr(
        ml_deployments.runtime,
        "activate_deployment",
        raise_error,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/"
        "unknown/activate"
    )

    assert response.status_code == 404


def test_activate_model_loading_failure_returns_500(
    client,
    monkeypatch,
):
    def raise_error(deployment_id):
        raise RuntimeError("Unable to load model.")

    monkeypatch.setattr(
        ml_deployments.runtime,
        "activate_deployment",
        raise_error,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001/activate"
    )

    assert response.status_code == 500


def test_stop_deployment(client, monkeypatch):
    expected = sample_deployment()
    expected["status"] = "STOPPED"

    monkeypatch.setattr(
        ml_deployments.runtime,
        "stop_deployment",
        lambda deployment_id: expected,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001/stop"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "STOPPED"


def test_stop_missing_deployment_returns_404(
    client,
    monkeypatch,
):
    def raise_error(deployment_id):
        raise ValueError("Deployment not found.")

    monkeypatch.setattr(
        ml_deployments.runtime,
        "stop_deployment",
        raise_error,
    )

    response = client.post(
        "/api/ai/model-studio/deployments/"
        "unknown/stop"
    )

    assert response.status_code == 404


def test_manual_active_status_update_returns_422(client):
    response = client.patch(
        "/api/ai/model-studio/deployments/"
        "deployment-test-001/status",
        json={"status": "ACTIVE"},
    )

    assert response.status_code == 422

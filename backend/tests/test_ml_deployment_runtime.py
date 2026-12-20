import pytest

from app.services import ml_deployment_runtime as runtime


@pytest.fixture
def runtime_setup(monkeypatch):
    deployment = {
        "deployment_id": "deployment-123",
        "deployment_name": "devforge-model-v7",
        "model_name": "devforge-model",
        "model_version": "7",
        "alias": "champion",
        "status": "STOPPED",
        "error_message": None,
    }

    runtime._LOADED_MODELS.clear()

    status_updates = []

    def get_deployment(deployment_id):
        if deployment_id == deployment["deployment_id"]:
            return deployment.copy()
        return None

    def update_status(deployment_id, status, error_message=None):
        updated = deployment.copy()
        updated["status"] = status
        updated["error_message"] = error_message
        status_updates.append((status, error_message))
        deployment["status"] = status
        deployment["error_message"] = error_message
        return updated

    monkeypatch.setattr(
        runtime.deployments,
        "get_deployment",
        get_deployment,
    )
    monkeypatch.setattr(
        runtime.deployments,
        "update_deployment_status",
        update_status,
    )
    monkeypatch.setattr(
        runtime.deployments,
        "list_deployments",
        lambda limit=100, offset=0: [deployment.copy()],
    )
    monkeypatch.setattr(
        runtime.tracking,
        "get_model_version_details",
        lambda model_name, version: {"status": "READY"},
    )
    monkeypatch.setattr(
        runtime.tracking,
        "ensure_mlflow_storage",
        lambda: None,
    )

    yield {
        "deployment": deployment,
        "status_updates": status_updates,
    }

    runtime._LOADED_MODELS.clear()


def test_activate_deployment_loads_exact_model_version(
    runtime_setup,
    monkeypatch,
):
    loaded_models = []

    def load_model(model_uri):
        loaded_models.append(model_uri)
        return {"model": "loaded"}

    monkeypatch.setattr(runtime, "_load_model", load_model)

    result = runtime.activate_deployment("deployment-123")

    assert result["status"] == "ACTIVE"
    assert loaded_models == ["models:/devforge-model/7"]
    assert runtime.is_deployment_loaded("deployment-123")
    assert runtime.get_loaded_model("deployment-123") == {
        "model": "loaded"
    }
    assert runtime_setup["status_updates"] == [("ACTIVE", None)]

def test_activate_deployment_does_not_load_model_twice(
    runtime_setup,
    monkeypatch,
):
    load_calls = []

    monkeypatch.setattr(
        runtime,
        "_load_model",
        lambda uri: load_calls.append(uri) or object(),
    )

    runtime.activate_deployment("deployment-123")
    second_result = runtime.activate_deployment("deployment-123")

    assert second_result["status"] == "ACTIVE"
    assert len(load_calls) == 1
    assert runtime_setup["status_updates"] == [("ACTIVE", None)]


def test_activate_deployment_rejects_missing_deployment():
    with pytest.raises(ValueError, match="Deployment not found"):
        runtime.activate_deployment("missing-deployment")


def test_activate_deployment_marks_non_ready_model_failed(
    runtime_setup,
    monkeypatch,
):
    monkeypatch.setattr(
        runtime.tracking,
        "get_model_version_details",
        lambda model_name, version: {"status": "PENDING_REGISTRATION"},
    )

    with pytest.raises(RuntimeError, match="not READY"):
        runtime.activate_deployment("deployment-123")

    assert not runtime.is_deployment_loaded("deployment-123")
    assert runtime_setup["deployment"]["status"] == "FAILED"
    assert "not READY" in runtime_setup["deployment"]["error_message"]


def test_activate_deployment_marks_load_failure_failed(
    runtime_setup,
    monkeypatch,
):
    def fail_loading(model_uri):
        raise RuntimeError("Model loading failed")

    monkeypatch.setattr(
        runtime,
        "_load_model",
        fail_loading,
    )

    with pytest.raises(RuntimeError, match="Model loading failed"):
        runtime.activate_deployment("deployment-123")

    assert not runtime.is_deployment_loaded("deployment-123")
    assert runtime_setup["deployment"]["status"] == "FAILED"
    assert "Model loading failed" in runtime_setup["deployment"]["error_message"]


def test_stop_deployment_unloads_model(runtime_setup):
    runtime._LOADED_MODELS["deployment-123"] = {"model": "loaded"}

    result = runtime.stop_deployment("deployment-123")

    assert result["status"] == "STOPPED"
    assert not runtime.is_deployment_loaded("deployment-123")
    assert runtime_setup["status_updates"] == [("STOPPED", None)]


def test_stop_deployment_rejects_missing_deployment():
    with pytest.raises(ValueError, match="Deployment not found"):
        runtime.stop_deployment("missing-deployment")


def test_get_loaded_model_rejects_inactive_deployment():
    with pytest.raises(ValueError, match="not active"):
        runtime.get_loaded_model("deployment-123")


def test_restore_active_deployments_reloads_persisted_active_models(
    runtime_setup,
    monkeypatch,
):
    runtime_setup["deployment"]["status"] = "ACTIVE"

    monkeypatch.setattr(
        runtime,
        "_load_model",
        lambda uri: {"model": "restored"},
    )

    result = runtime.restore_active_deployments()

    assert result == {"restored": 1, "failed": 0}
    assert runtime.is_deployment_loaded("deployment-123")
    assert runtime.get_loaded_model("deployment-123") == {
        "model": "restored"
    }

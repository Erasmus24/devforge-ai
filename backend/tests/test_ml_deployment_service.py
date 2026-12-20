import pytest

from app.services import ml_deployment_service as deployments


@pytest.fixture
def deployment_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(
        deployments,
        "DATABASE_DIR",
        tmp_path / "model_studio",
    )
    monkeypatch.setattr(
        deployments,
        "DATABASE_PATH",
        tmp_path / "model_studio" / "deployments.db",
    )
    monkeypatch.setattr(
        deployments.tracking,
        "get_model_version_details",
        lambda model_name, version: {
            "name": model_name,
            "version": str(version),
            "status": "READY",
        },
    )
    monkeypatch.setattr(
        deployments.tracking,
        "get_registered_model_details",
        lambda model_name: {
            "name": model_name,
            "aliases": {},
        },
    )
    deployments.initialize_deployment_database()


def test_create_deployment_persists_stopped_record(
    deployment_environment,
):
    result = deployments.create_deployment(
        model_name="Customer-Churn-Model",
        model_version="2",
    )

    assert result["deployment_id"]
    assert result["deployment_name"] == "Customer-Churn-Model-v2"
    assert result["model_name"] == "Customer-Churn-Model"
    assert result["model_version"] == "2"
    assert result["status"] == "STOPPED"
    assert result["error_message"] is None

    saved = deployments.get_deployment(result["deployment_id"])
    assert saved == result


def test_create_deployment_validates_mlflow_version(
    deployment_environment,
    monkeypatch,
):
    monkeypatch.setattr(
        deployments.tracking,
        "get_model_version_details",
        lambda *args: {
            "name": "Unavailable-Model",
            "version": "1",
            "status": "PENDING_REGISTRATION",
        },
    )

    with pytest.raises(ValueError, match="not READY"):
        deployments.create_deployment(
            model_name="Unavailable-Model",
            model_version="1",
        )

    assert deployments.list_deployments() == []


def test_create_deployment_rejects_invalid_alias(
    deployment_environment,
):
    with pytest.raises(ValueError, match="Alias must"):
        deployments.create_deployment(
            model_name="Customer-Churn-Model",
            model_version="1",
            alias="production",
        )


def test_list_deployments_returns_newest_first(
    deployment_environment,
):
    first = deployments.create_deployment(
        model_name="Model-A",
        model_version="1",
    )
    second = deployments.create_deployment(
        model_name="Model-B",
        model_version="2",
    )

    results = deployments.list_deployments()

    assert len(results) == 2
    assert results[0]["deployment_id"] == second["deployment_id"]
    assert results[1]["deployment_id"] == first["deployment_id"]


def test_update_deployment_status_and_error(
    deployment_environment,
):
    created = deployments.create_deployment(
        model_name="Customer-Churn-Model",
        model_version="1",
    )

    updated = deployments.update_deployment_status(
        created["deployment_id"],
        "FAILED",
        "Model loading failed.",
    )

    assert updated["status"] == "FAILED"
    assert updated["error_message"] == "Model loading failed."
    assert updated["updated_at"] >= created["updated_at"]


def test_update_rejects_invalid_status(
    deployment_environment,
):
    created = deployments.create_deployment(
        model_name="Customer-Churn-Model",
        model_version="1",
    )

    with pytest.raises(ValueError, match="Invalid deployment status"):
        deployments.update_deployment_status(
            created["deployment_id"],
            "DEPLOYED",
        )


def test_active_deployment_cannot_be_deleted(
    deployment_environment,
):
    created = deployments.create_deployment(
        model_name="Customer-Churn-Model",
        model_version="1",
    )
    deployments.update_deployment_status(
        created["deployment_id"],
        "ACTIVE",
    )

    with pytest.raises(ValueError, match="Stop the deployment"):
        deployments.delete_deployment(created["deployment_id"])


def test_stopped_deployment_can_be_deleted(
    deployment_environment,
):
    created = deployments.create_deployment(
        model_name="Customer-Churn-Model",
        model_version="1",
    )

    deployments.delete_deployment(created["deployment_id"])

    assert deployments.get_deployment(created["deployment_id"]) is None


def test_missing_deployment_update_fails(
    deployment_environment,
):
    with pytest.raises(ValueError, match="Deployment not found"):
        deployments.update_deployment_status(
            "missing-deployment",
            "STOPPED",
        )


def test_list_deployments_validates_pagination(
    deployment_environment,
):
    with pytest.raises(ValueError, match="Limit"):
        deployments.list_deployments(limit=0)

    with pytest.raises(ValueError, match="Offset"):
        deployments.list_deployments(offset=-1)



def test_create_deployment_rejects_unassigned_alias(
    deployment_environment,
):
    with pytest.raises(ValueError, match="is not assigned"):
        deployments.create_deployment(
            model_name="Customer-Churn-Model",
            model_version="1",
            alias="champion",
        )

    assert deployments.list_deployments() == []


def test_create_deployment_rejects_alias_pointing_to_different_version(
    deployment_environment,
    monkeypatch,
):
    monkeypatch.setattr(
        deployments.tracking,
        "get_registered_model_details",
        lambda model_name: {
            "name": model_name,
            "aliases": {"champion": "2"},
        },
    )

    with pytest.raises(ValueError, match="not version 1"):
        deployments.create_deployment(
            model_name="Customer-Churn-Model",
            model_version="1",
            alias="champion",
        )

    assert deployments.list_deployments() == []


def test_create_deployment_accepts_alias_pointing_to_exact_version(
    deployment_environment,
    monkeypatch,
):
    monkeypatch.setattr(
        deployments.tracking,
        "get_registered_model_details",
        lambda model_name: {
            "name": model_name,
            "aliases": {"champion": "2"},
        },
    )

    result = deployments.create_deployment(
        model_name="Customer-Churn-Model",
        model_version="2",
        alias="champion",
    )

    assert result["model_version"] == "2"
    assert result["alias"] == "champion"
    assert result["status"] == "STOPPED"

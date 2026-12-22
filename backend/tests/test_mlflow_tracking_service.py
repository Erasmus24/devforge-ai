import numpy as np
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.services import mlflow_tracking_service as tracking


@pytest.fixture
def isolated_mlflow(tmp_path, monkeypatch):
    mlflow_dir = tmp_path / "mlflow"

    monkeypatch.setattr(tracking, "MLFLOW_DIR", mlflow_dir)
    monkeypatch.setattr(
        tracking,
        "DATABASE_PATH",
        mlflow_dir / "mlflow.db",
    )
    monkeypatch.setattr(
        tracking,
        "ARTIFACT_DIR",
        mlflow_dir / "artifacts",
    )

    tracking.ensure_mlflow_storage()

    return mlflow_dir


def test_ensure_mlflow_storage_creates_database_and_experiment(
    isolated_mlflow,
):
    assert tracking.DATABASE_PATH.exists()
    assert tracking.ARTIFACT_DIR.exists()

    experiments = tracking.list_experiments()

    experiment = next(
        (
            item
            for item in experiments
            if item["name"] == tracking.EXPERIMENT_NAME
        ),
        None,
    )

    assert experiment is not None
    assert experiment["experiment_id"] is not None
    assert experiment["artifact_location"]


def test_log_training_run_registers_model_and_records_metadata(
    isolated_mlflow,
):
    features = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.1, 0.9],
        [0.9, 0.1],
    ])
    target = np.array([0, 1, 0, 1, 0, 1])

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    model.fit(features, target)

    result = tracking.log_training_run(
        model=model,
        model_name="devforge-mlflow-test-model",
        params={
            "task": "classification",
            "algorithm": "logistic_regression",
            "random_state": 42,
        },
        metrics={
            "accuracy": 1.0,
            "precision": 1.0,
            "confusion_matrix": [[3, 0], [0, 3]],
        },
        tags={
            "source": "automated_test",
            "dataset_id": "test-dataset",
        },
    )

    assert result["run_id"]
    assert result["model_uri"]
    assert result["registered_model_name"] == (
        "devforge-mlflow-test-model"
    )
    assert result["registered_model_version"] == "1"

    experiments = tracking.list_experiments()
    experiment = next(
        item
        for item in experiments
        if item["name"] == tracking.EXPERIMENT_NAME
    )

    runs = tracking.list_experiment_runs(
        experiment["experiment_id"],
        max_results=10,
    )

    run = next(
        item for item in runs
        if item["run_id"] == result["run_id"]
    )

    assert run["status"] == "FINISHED"
    assert run["params"]["task"] == "classification"
    assert run["params"]["algorithm"] == "logistic_regression"
    assert run["metrics"]["accuracy"] == pytest.approx(1.0)
    assert run["tags"]["source"] == "automated_test"
    assert run["tags"]["dataset_id"] == "test-dataset"

    registered_models = tracking.list_registered_models()

    registered_model = next(
        item for item in registered_models
        if item["name"] == "devforge-mlflow-test-model"
    )

    assert registered_model["latest_versions"]

    versions = tracking.list_model_versions(
        "devforge-mlflow-test-model"
    )

    assert len(versions) == 1
    assert versions[0]["version"] == 1
    assert versions[0]["run_id"] == result["run_id"]
def _create_registered_test_version(model_name):
    features = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.1, 0.9],
        [0.9, 0.1],
    ])
    target = np.array([0, 1, 0, 1, 0, 1])

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42)),
    ])
    model.fit(features, target)

    return tracking.log_training_run(
        model=model,
        model_name=model_name,
        params={"task": "classification"},
        metrics={"accuracy": 1.0},
        tags={"source": "lifecycle_test"},
    )


def test_model_registry_lifecycle_and_rollback(isolated_mlflow):
    model_name = "devforge-lifecycle-test"

    first = _create_registered_test_version(model_name)
    second = _create_registered_test_version(model_name)

    version_one = first["registered_model_version"]
    version_two = second["registered_model_version"]

    assert version_one == "1"
    assert version_two == "2"

    # Verify model and version detail retrieval.
    details = tracking.get_registered_model_details(model_name)

    assert details["name"] == model_name
    assert len(details["versions"]) == 2

    version_details = tracking.get_model_version_details(
        model_name,
        version_two,
    )
    assert version_details["version"] == version_two
    assert version_details["status"] == "READY"

    # Assign candidate and champion aliases.
    candidate = tracking.set_model_alias(
        model_name,
        "candidate",
        version_two,
    )
    assert candidate["version"] == version_two

    champion = tracking.set_model_alias(
        model_name,
        "champion",
        version_two,
    )
    assert champion["version"] == version_two

    # Roll back by reassigning champion to the previous READY version.
    rollback = tracking.set_model_alias(
        model_name,
        "champion",
        version_one,
    )
    assert rollback["version"] == version_one

    details = tracking.get_registered_model_details(model_name)
    assert details["aliases"]["candidate"] == version_two
    assert details["aliases"]["champion"] == version_one

    # Update model and version descriptions.
    model_description = tracking.update_model_description(
        model_name,
        "DevForge lifecycle integration test model.",
    )
    assert model_description["description"] == (
        "DevForge lifecycle integration test model."
    )

    version_description = tracking.update_model_version_description(
        model_name,
        version_two,
        "Candidate version for lifecycle testing.",
    )
    assert version_description["description"] == (
        "Candidate version for lifecycle testing."
    )

    # Create and retrieve model/version tags.
    tracking.set_model_tag(model_name, "environment", "test")
    tracking.set_model_version_tag(
        model_name,
        version_two,
        "approval",
        "pending",
    )

    details = tracking.get_registered_model_details(model_name)
    assert details["tags"]["environment"] == "test"

    version_details = tracking.get_model_version_details(
        model_name,
        version_two,
    )
    assert version_details["tags"]["approval"] == "pending"

    # Delete tags and aliases.
    tracking.delete_model_tag(model_name, "environment")
    tracking.delete_model_version_tag(
        model_name,
        version_two,
        "approval",
    )
    tracking.delete_model_alias(model_name, "candidate")

    details = tracking.get_registered_model_details(model_name)
    assert "environment" not in details["tags"]
    assert "candidate" not in details["aliases"]
    assert details["aliases"]["champion"] == version_one

    version_details = tracking.get_model_version_details(
        model_name,
        version_two,
    )
    assert "approval" not in version_details["tags"]


def test_model_alias_rejects_unsupported_alias(isolated_mlflow):
    with pytest.raises(ValueError, match="candidate.*champion"):
        tracking.set_model_alias(
            "unused-model",
            "production",
            "1",
        )


def test_model_alias_rejects_non_ready_version(
    isolated_mlflow,
    monkeypatch,
):
    class FakeClient:
        def get_model_version(self, name, version):
            return type(
                "ModelVersion",
                (),
                {"status": "PENDING"},
            )()

    monkeypatch.setattr(
        tracking,
        "get_mlflow_client",
        lambda: FakeClient(),
    )

    with pytest.raises(ValueError, match="not READY"):
        tracking.set_model_alias(
            "pending-model",
            "champion",
            "1",
        )


# ---------------------------------------------------------------------------
# MLflow training run details service tests
# ---------------------------------------------------------------------------

def test_get_training_run_details(isolated_mlflow):
    model_name = "devforge-run-details-test"

    result = _create_registered_test_version(model_name)

    details = tracking.get_training_run_details(
        result["run_id"]
    )

    assert details["run_id"] == result["run_id"]
    assert details["experiment_id"]
    assert details["status"] == "FINISHED"
    assert details["start_time"] is not None
    assert details["artifact_uri"]
    assert details["params"]["task"] == "classification"
    assert details["metrics"]["accuracy"] == pytest.approx(1.0)
    assert details["tags"]["source"] == "lifecycle_test"


def test_get_training_run_details_rejects_empty_run_id():
    with pytest.raises(
        ValueError,
        match="Run ID must be a non-empty string",
    ):
        tracking.get_training_run_details("")


def test_get_training_run_details_rejects_whitespace_run_id():
    with pytest.raises(
        ValueError,
        match="Run ID must be a non-empty string",
    ):
        tracking.get_training_run_details("   ")

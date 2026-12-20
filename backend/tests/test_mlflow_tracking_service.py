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

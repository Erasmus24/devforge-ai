import logging
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

MODEL_STUDIO_DIR = Path(__file__).resolve().parents[2] / "data" / "model_studio"
MLFLOW_DIR = MODEL_STUDIO_DIR / "mlflow"
DATABASE_PATH = MLFLOW_DIR / "mlflow.db"
ARTIFACT_DIR = MLFLOW_DIR / "artifacts"

EXPERIMENT_NAME = "DevForge Model Studio"


def _tracking_uri() -> str:
    return f"sqlite:///{DATABASE_PATH.as_posix()}"


def ensure_mlflow_storage() -> None:
    """Initialize persistent local MLflow storage and the main experiment."""
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(_tracking_uri())

    client = MlflowClient(tracking_uri=_tracking_uri())
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        client.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_DIR.as_uri(),
        )

    logger.info("MLflow tracking storage initialized: %s", DATABASE_PATH)


def get_mlflow_client() -> MlflowClient:
    ensure_mlflow_storage()
    return MlflowClient(tracking_uri=_tracking_uri())


def log_training_run(
    *,
    model: Any,
    model_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Log a trained sklearn pipeline and register it in MLflow."""
    ensure_mlflow_storage()

    client = MlflowClient(tracking_uri=_tracking_uri())
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError("MLflow experiment could not be initialized.")

    safe_tags = {
        str(key): str(value)
        for key, value in (tags or {}).items()
        if value is not None
    }

    numeric_metrics: dict[str, float] = {}

    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric_value = float(value)
            if numeric_value == numeric_value and abs(numeric_value) != float("inf"):
                numeric_metrics[str(key)] = numeric_value

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=model_name,
        tags=safe_tags,
    ) as run:
        for key, value in params.items():
            if value is not None:
                mlflow.log_param(str(key), str(value))

        if numeric_metrics:
            mlflow.log_metrics(numeric_metrics)

        # Preserve non-scalar metrics such as confusion matrices and class labels.
        mlflow.log_dict(metrics, "evaluation_metrics.json")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=model_name,
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        run_id = run.info.run_id
        model_uri = model_info.model_uri

    registered_version = getattr(model_info, "registered_model_version", None)

    if registered_version is None:
        versions = client.search_model_versions(
            filter_string=f"name='{model_name}'"
        )
        matching_versions = [
            version
            for version in versions
            if version.run_id == run_id
        ]
        if matching_versions:
            registered_version = matching_versions[0].version

    return {
        "run_id": run_id,
        "model_uri": model_uri,
        "registered_model_name": model_name,
        "registered_model_version": (
            str(registered_version) if registered_version is not None else None
        ),
    }


def list_experiments() -> list[dict[str, Any]]:
    client = get_mlflow_client()
    experiments = client.search_experiments(
        view_type=ViewType.ACTIVE_ONLY,
        max_results=1000,
    )

    return [
        {
            "experiment_id": item.experiment_id,
            "name": item.name,
            "artifact_location": item.artifact_location,
            "lifecycle_stage": item.lifecycle_stage,
        }
        for item in experiments
    ]


def list_experiment_runs(
    experiment_id: str,
    max_results: int = 100,
) -> list[dict[str, Any]]:
    client = get_mlflow_client()

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        run_view_type=ViewType.ACTIVE_ONLY,
        max_results=max(1, min(max_results, 500)),
        order_by=["start_time DESC"],
    )

    return [
        {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
            "artifact_uri": run.info.artifact_uri,
            "params": run.data.params,
            "metrics": run.data.metrics,
            "tags": run.data.tags,
        }
        for run in runs
    ]


def list_registered_models() -> list[dict[str, Any]]:
    client = get_mlflow_client()
    models = client.search_registered_models(max_results=500)

    return [
        {
            "name": model.name,
            "description": model.description,
            "latest_versions": [
                {
                    "version": version.version,
                    "run_id": version.run_id,
                    "status": version.status,
                    "current_stage": version.current_stage,
                    "source": version.source,
                }
                for version in (model.latest_versions or [])
            ],
        }
        for model in models
    ]


def list_model_versions(model_name: str) -> list[dict[str, Any]]:
    client = get_mlflow_client()
    versions = client.search_model_versions(
        filter_string=f"name='{model_name}'"
    )

    return [
        {
            "name": version.name,
            "version": version.version,
            "run_id": version.run_id,
            "status": version.status,
            "current_stage": version.current_stage,
            "source": version.source,
            "creation_timestamp": version.creation_timestamp,
        }
        for version in versions
    ]

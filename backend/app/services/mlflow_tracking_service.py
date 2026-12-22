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



def get_training_run_details(run_id: str) -> dict[str, Any]:
    """Retrieve metadata for one MLflow training run."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Run ID must be a non-empty string.")

    client = get_mlflow_client()
    run = client.get_run(run_id.strip())

    return {
        "run_id": run.info.run_id,
        "experiment_id": run.info.experiment_id,
        "status": run.info.status,
        "start_time": run.info.start_time,
        "end_time": run.info.end_time,
        "artifact_uri": run.info.artifact_uri,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "tags": dict(run.data.tags),
    }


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
from typing import Literal


ModelAlias = Literal["candidate", "champion"]


def _validate_model_alias(alias: str) -> None:
    if alias not in {"candidate", "champion"}:
        raise ValueError(
            "Alias must be either 'candidate' or 'champion'."
        )


def _model_version_to_dict(version: Any) -> dict[str, Any]:
    return {
        "name": version.name,
        "version": str(version.version),
        "run_id": version.run_id,
        "status": version.status,
        "source": version.source,
        "description": version.description,
        "creation_timestamp": version.creation_timestamp,
        "last_updated_timestamp": version.last_updated_timestamp,
        "aliases": list(getattr(version, "aliases", []) or []),
        "tags": dict(version.tags or {}),
    }


def get_registered_model_details(
    model_name: str,
) -> dict[str, Any]:
    """Retrieve complete metadata for a registered model."""
    client = get_mlflow_client()
    model = client.get_registered_model(model_name)

    versions = client.search_model_versions(
        filter_string=f"name='{model_name}'",
        max_results=1000,
    )

    # Sort locally because MLflow 3.18.2 does not support
    # ordering model-version searches by the version field.
    versions = sorted(
        versions,
        key=lambda item: int(item.version),
        reverse=True,
    )

    return {
        "name": model.name,
        "description": model.description,
        "creation_timestamp": model.creation_timestamp,
        "last_updated_timestamp": model.last_updated_timestamp,
        "aliases": {
            alias: str(version)
            for alias, version in (model.aliases or {}).items()
        },
        "tags": dict(model.tags or {}),
        "versions": [
            _model_version_to_dict(version)
            for version in versions
        ],
    }



def get_model_version_details(
    model_name: str,
    version: str,
) -> dict[str, Any]:
    """Retrieve detailed metadata for one model version."""
    client = get_mlflow_client()
    model_version = client.get_model_version(
        name=model_name,
        version=version,
    )

    return _model_version_to_dict(model_version)


def set_model_alias(
    model_name: str,
    alias: str,
    version: str,
) -> dict[str, Any]:
    """Assign candidate or champion to a ready model version."""
    _validate_model_alias(alias)

    client = get_mlflow_client()

    model_version = client.get_model_version(
        name=model_name,
        version=version,
    )

    if model_version.status != "READY":
        raise ValueError(
            f"Model version {version} is not READY "
            "and cannot be promoted."
        )

    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(version),
    )

    updated_version = client.get_model_version_by_alias(
        name=model_name,
        alias=alias,
    )

    return {
        "model_name": model_name,
        "alias": alias,
        "version": str(updated_version.version),
        "status": "assigned",
    }


def delete_model_alias(
    model_name: str,
    alias: str,
) -> dict[str, str]:
    """Remove a candidate or champion alias."""
    _validate_model_alias(alias)

    client = get_mlflow_client()
    model = client.get_registered_model(model_name)

    if alias not in (model.aliases or {}):
        raise ValueError(
            f"Alias '{alias}' is not assigned to model '{model_name}'."
        )

    client.delete_registered_model_alias(
        name=model_name,
        alias=alias,
    )

    return {
        "model_name": model_name,
        "alias": alias,
        "status": "deleted",
    }


def update_model_description(
    model_name: str,
    description: str,
) -> dict[str, Any]:
    """Update the registered model description."""
    client = get_mlflow_client()

    model = client.update_registered_model(
        name=model_name,
        description=description,
    )

    return {
        "name": model.name,
        "description": model.description,
    }


def update_model_version_description(
    model_name: str,
    version: str,
    description: str,
) -> dict[str, Any]:
    """Update the description of an individual model version."""
    client = get_mlflow_client()

    model_version = client.update_model_version(
        name=model_name,
        version=version,
        description=description,
    )

    return _model_version_to_dict(model_version)


def set_model_tag(
    model_name: str,
    key: str,
    value: str,
) -> dict[str, str]:
    """Set a registered model tag."""
    client = get_mlflow_client()

    client.set_registered_model_tag(
        name=model_name,
        key=key,
        value=value,
    )

    return {
        "model_name": model_name,
        "key": key,
        "value": value,
    }


def delete_model_tag(
    model_name: str,
    key: str,
) -> dict[str, str]:
    """Delete a registered model tag."""
    client = get_mlflow_client()

    client.delete_registered_model_tag(
        name=model_name,
        key=key,
    )

    return {
        "model_name": model_name,
        "key": key,
        "status": "deleted",
    }


def set_model_version_tag(
    model_name: str,
    version: str,
    key: str,
    value: str,
) -> dict[str, str]:
    """Set a tag on an individual model version."""
    client = get_mlflow_client()

    client.set_model_version_tag(
        name=model_name,
        version=version,
        key=key,
        value=value,
    )

    return {
        "model_name": model_name,
        "version": str(version),
        "key": key,
        "value": value,
    }


def delete_model_version_tag(
    model_name: str,
    version: str,
    key: str,
) -> dict[str, str]:
    """Delete a tag from an individual model version."""
    client = get_mlflow_client()

    client.delete_model_version_tag(
        name=model_name,
        version=version,
        key=key,
    )

    return {
        "model_name": model_name,
        "version": str(version),
        "key": key,
        "status": "deleted",
    }

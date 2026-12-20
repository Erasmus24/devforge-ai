import logging
from threading import RLock
from typing import Any

import mlflow

from app.services import ml_deployment_service as deployments
from app.services import mlflow_tracking_service as tracking


logger = logging.getLogger(__name__)

# Models are cached per deployment, not per alias or model name.
_LOADED_MODELS: dict[str, Any] = {}
_RUNTIME_LOCK = RLock()



def _load_model(model_uri: str) -> Any:
    """Load a registered MLflow model by its exact version URI."""
    return mlflow.pyfunc.load_model(model_uri)


def activate_deployment(deployment_id: str) -> dict[str, Any]:
    """Load the exact registered model version and activate its deployment."""
    with _RUNTIME_LOCK:
        deployment = deployments.get_deployment(deployment_id)

        if deployment is None:
            raise ValueError("Deployment not found.")

        if deployment_id in _LOADED_MODELS:
            return deployment

        model_name = deployment["model_name"]
        model_version = str(deployment["model_version"])

        try:
            version_details = tracking.get_model_version_details(
                model_name,
                model_version,
            )

            if version_details["status"] != "READY":
                raise ValueError(
                    f"Model version {model_version} is not READY."
                )

            # Always load the pinned version, never a moving alias.
            model_uri = f"models:/{model_name}/{model_version}"

            tracking.ensure_mlflow_storage()
            model = _load_model(model_uri)

            if model is None:
                raise RuntimeError("MLflow returned an empty model.")

            # Cache first; only mark ACTIVE after successful loading.
            _LOADED_MODELS[deployment_id] = model

            return deployments.update_deployment_status(
                deployment_id,
                "ACTIVE",
                None,
            )

        except Exception as exc:
            _LOADED_MODELS.pop(deployment_id, None)

            error_message = str(exc)[:5000]

            try:
                deployments.update_deployment_status(
                    deployment_id,
                    "FAILED",
                    error_message,
                )
            except Exception:
                logger.exception(
                    "Unable to persist failed deployment status: %s",
                    deployment_id,
                )

            logger.exception(
                "Unable to activate deployment %s",
                deployment_id,
            )

            raise RuntimeError(
                f"Unable to activate deployment: {error_message}"
            ) from exc


def stop_deployment(deployment_id: str) -> dict[str, Any]:
    """Unload a model and mark its deployment as stopped."""
    with _RUNTIME_LOCK:
        deployment = deployments.get_deployment(deployment_id)

        if deployment is None:
            raise ValueError("Deployment not found.")

        _LOADED_MODELS.pop(deployment_id, None)

        return deployments.update_deployment_status(
            deployment_id,
            "STOPPED",
            None,
        )


def get_loaded_model(deployment_id: str) -> Any:
    """Return a loaded model or raise if the deployment is not active."""
    with _RUNTIME_LOCK:
        model = _LOADED_MODELS.get(deployment_id)

        if model is None:
            raise ValueError("Deployment is not active.")

        return model


def is_deployment_loaded(deployment_id: str) -> bool:
    """Check whether a deployment has a model loaded in this process."""
    with _RUNTIME_LOCK:
        return deployment_id in _LOADED_MODELS


def restore_active_deployments() -> dict[str, int]:
    """Reload deployments persisted as ACTIVE after a backend restart."""
    active_deployments = [
        item
        for item in deployments.list_deployments(limit=500)
        if item["status"] == "ACTIVE"
    ]

    restored = 0
    failed = 0

    for deployment in active_deployments:
        try:
            activate_deployment(deployment["deployment_id"])
            restored += 1
        except Exception:
            failed += 1
            logger.exception(
                "Could not restore deployment %s",
                deployment["deployment_id"],
            )

    logger.info(
        "Deployment restoration complete: %s restored, %s failed.",
        restored,
        failed,
    )

    return {
        "restored": restored,
        "failed": failed,
    }

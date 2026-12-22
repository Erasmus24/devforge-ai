import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from app.services import mlflow_tracking_service as tracking


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai/model-studio/mlflow",
    tags=["Model Studio - MLflow"],
)


@router.get("/experiments")
def get_experiments() -> list[dict[str, Any]]:
    """List active MLflow experiments."""
    try:
        return tracking.list_experiments()

    except Exception as exc:
        logger.exception("Failed to retrieve MLflow experiments.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve MLflow experiments.",
        ) from exc


@router.get("/experiments/{experiment_id}/runs")
def get_experiment_runs(
    experiment_id: str,
    max_results: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    """Retrieve runs belonging to an MLflow experiment."""
    try:
        experiments = tracking.list_experiments()

        if not any(
            item["experiment_id"] == experiment_id
            for item in experiments
        ):
            raise HTTPException(
                status_code=404,
                detail="MLflow experiment not found.",
            )

        return tracking.list_experiment_runs(
            experiment_id,
            max_results=max_results,
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to retrieve MLflow experiment runs."
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve MLflow experiment runs.",
        ) from exc


@router.get("/runs/{run_id}")
def get_training_run_details(
    run_id: str,
) -> dict[str, Any]:
    """Retrieve metadata for an individual MLflow training run."""
    try:
        return tracking.get_training_run_details(run_id)
    except Exception as exc:
        _handle_lifecycle_error(exc, "get training run details")

@router.get("/models")
def get_registered_models() -> list[dict[str, Any]]:
    """List registered MLflow models."""
    try:
        return tracking.list_registered_models()

    except Exception as exc:
        logger.exception("Failed to retrieve registered MLflow models.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve registered MLflow models.",
        ) from exc


@router.get("/models/{model_name}/versions")
def get_model_versions(
    model_name: str,
) -> list[dict[str, Any]]:
    """Retrieve versions of a registered MLflow model."""
    try:
        models = tracking.list_registered_models()

        if not any(
            item["name"] == model_name
            for item in models
        ):
            raise HTTPException(
                status_code=404,
                detail="Registered MLflow model not found.",
            )

        return tracking.list_model_versions(model_name)

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to retrieve MLflow model versions."
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve MLflow model versions.",
        ) from exc
class ModelAliasRequest(BaseModel):
    version: str = Field(min_length=1, max_length=64)

class ModelDescriptionRequest(BaseModel):
    description: str = Field(max_length=5000)

class ModelTagRequest(BaseModel):
    key: str = Field(min_length=1, max_length=250)
    value: str = Field(max_length=5000)

def _handle_lifecycle_error(
    exc: Exception,
    operation: str,
) -> None:
    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    if isinstance(exc, MlflowException):
        error_code = getattr(exc, "error_code", None)

        if error_code == "RESOURCE_DOES_NOT_EXIST":
            raise HTTPException(
                status_code=404,
                detail="Requested MLflow resource was not found.",
            ) from exc

        if error_code in {
            "INVALID_PARAMETER_VALUE",
            "INVALID_STATE",
        }:
            raise HTTPException(
                status_code=400,
                detail="Invalid MLflow registry operation.",
            ) from exc

    logger.exception("MLflow lifecycle operation failed: %s", operation)

    raise HTTPException(
        status_code=500,
        detail="Unable to complete the MLflow lifecycle operation.",
    ) from exc

@router.get("/models/{model_name}/details")
def get_model_details(
    model_name: str,
) -> dict[str, Any]:
    """Retrieve registered model metadata and complete version history."""
    try:
        return tracking.get_registered_model_details(model_name)
    except Exception as exc:
        _handle_lifecycle_error(exc, "get model details")

@router.get("/models/{model_name}/versions/{version}")
def get_model_version_details(
    model_name: str,
    version: str,
) -> dict[str, Any]:
    """Retrieve metadata for a specific registered model version."""
    try:
        return tracking.get_model_version_details(model_name, version)
    except Exception as exc:
        _handle_lifecycle_error(exc, "get model version details")

@router.put("/models/{model_name}/aliases/{alias}")
def assign_model_alias(
    model_name: str,
    alias: Literal["candidate", "champion"],
    request: ModelAliasRequest,
) -> dict[str, Any]:
    """Assign candidate or champion to a ready model version."""
    try:
        return tracking.set_model_alias(
            model_name,
            alias,
            request.version,
        )
    except Exception as exc:
        _handle_lifecycle_error(exc, "assign model alias")

@router.delete("/models/{model_name}/aliases/{alias}")
def remove_model_alias(
    model_name: str,
    alias: Literal["candidate", "champion"],
) -> dict[str, str]:
    """Remove a lifecycle alias from a registered model."""
    try:
        return tracking.delete_model_alias(model_name, alias)
    except Exception as exc:
        _handle_lifecycle_error(exc, "remove model alias")

@router.patch("/models/{model_name}/description")
def update_model_description(
    model_name: str,
    request: ModelDescriptionRequest,
) -> dict[str, Any]:
    """Update registered model documentation."""
    try:
        return tracking.update_model_description(
            model_name,
            request.description,
        )
    except Exception as exc:
        _handle_lifecycle_error(exc, "update model description")

@router.patch("/models/{model_name}/versions/{version}/description")
def update_model_version_description(
    model_name: str,
    version: str,
    request: ModelDescriptionRequest,
) -> dict[str, Any]:
    """Update documentation for an individual model version."""
    try:
        return tracking.update_model_version_description(
            model_name,
            version,
            request.description,
        )
    except Exception as exc:
        _handle_lifecycle_error(exc, "update version description")

@router.put("/models/{model_name}/tags")
def set_registered_model_tag(
    model_name: str,
    request: ModelTagRequest,
) -> dict[str, str]:
    """Create or update a registered model tag."""
    try:
        return tracking.set_model_tag(
            model_name,
            request.key,
            request.value,
        )
    except Exception as exc:
        _handle_lifecycle_error(exc, "set model tag")

@router.delete("/models/{model_name}/tags/{key}")
def delete_registered_model_tag(
    model_name: str,
    key: str,
) -> dict[str, str]:
    """Delete a registered model tag."""
    try:
        return tracking.delete_model_tag(model_name, key)
    except Exception as exc:
        _handle_lifecycle_error(exc, "delete model tag")

@router.put("/models/{model_name}/versions/{version}/tags")
def set_registered_model_version_tag(
    model_name: str,
    version: str,
    request: ModelTagRequest,
) -> dict[str, str]:
    """Create or update a model version tag."""
    try:
        return tracking.set_model_version_tag(
            model_name,
            version,
            request.key,
            request.value,
        )
    except Exception as exc:
        _handle_lifecycle_error(exc, "set model version tag")

@router.delete("/models/{model_name}/versions/{version}/tags/{key}")
def delete_registered_model_version_tag(
    model_name: str,
    version: str,
    key: str,
) -> dict[str, str]:
    """Delete a model version tag."""
    try:
        return tracking.delete_model_version_tag(
            model_name,
            version,
            key,
        )
    except Exception as exc:
        _handle_lifecycle_error(exc, "delete model version tag")

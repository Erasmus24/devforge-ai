import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field

from app.services import ml_deployment_service as deployments
from app.services import ml_deployment_runtime as runtime
from app.services import ml_inference_service as inference


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai/model-studio/deployments",
    tags=["Model Studio - Deployments"],
)


class DeploymentCreateRequest(BaseModel):
    model_name: str = Field(min_length=1, max_length=250)
    model_version: str = Field(min_length=1, max_length=64)
    deployment_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=250,
    )
    alias: Literal["candidate", "champion"] | None = None


class DeploymentStatusRequest(BaseModel):
    status: Literal["STOPPED", "FAILED"]
    error_message: str | None = Field(
        default=None,
        max_length=5000,
    )


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=1000,
    )


def _handle_deployment_error(
    exc: Exception,
    operation: str,
) -> None:
    if isinstance(exc, ValueError):
        message = str(exc)

        if message == "Deployment not found.":
            raise HTTPException(
                status_code=404,
                detail=message,
            ) from exc

        raise HTTPException(
            status_code=400,
            detail=message,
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
                detail="Invalid MLflow deployment operation.",
            ) from exc

    logger.exception(
        "Deployment API operation failed: %s",
        operation,
    )

    raise HTTPException(
        status_code=500,
        detail="Unable to complete the deployment operation.",
    ) from exc


@router.post("/", status_code=201)
def create_model_deployment(
    request: DeploymentCreateRequest,
) -> dict[str, Any]:
    """Register a deployment for a READY MLflow model version."""
    try:
        return deployments.create_deployment(
            model_name=request.model_name,
            model_version=request.model_version,
            deployment_name=request.deployment_name,
            alias=request.alias,
        )
    except Exception as exc:
        _handle_deployment_error(exc, "create deployment")


@router.get("/")
def get_model_deployments(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[dict[str, Any]]:
    """List registered model deployments."""
    try:
        return deployments.list_deployments(
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        _handle_deployment_error(exc, "list deployments")


@router.get("/{deployment_id}")
def get_model_deployment(
    deployment_id: str,
) -> dict[str, Any]:
    """Retrieve a deployment by its ID."""
    try:
        result = deployments.get_deployment(deployment_id)

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Deployment not found.",
            )

        return result

    except HTTPException:
        raise
    except Exception as exc:
        _handle_deployment_error(exc, "get deployment")


@router.patch("/{deployment_id}/status")
def update_model_deployment_status(
    deployment_id: str,
    request: DeploymentStatusRequest,
) -> dict[str, Any]:
    """Update deployment lifecycle status and optional error details."""
    try:
        return deployments.update_deployment_status(
            deployment_id,
            request.status,
            request.error_message,
        )
    except Exception as exc:
        _handle_deployment_error(exc, "update deployment status")


@router.delete("/{deployment_id}")
def delete_model_deployment(
    deployment_id: str,
) -> dict[str, str]:
    """Delete a deployment that is not active."""
    try:
        deployments.delete_deployment(deployment_id)

        return {
            "deployment_id": deployment_id,
            "message": "Deployment deleted successfully.",
        }
    except Exception as exc:
        _handle_deployment_error(exc, "delete deployment")

@router.post("/{deployment_id}/activate")
def activate_model_deployment(
    deployment_id: str,
) -> dict[str, Any]:
    """Load the registered model and activate its deployment."""
    try:
        return runtime.activate_deployment(deployment_id)
    except Exception as exc:
        _handle_deployment_error(exc, "activate deployment")


@router.post("/{deployment_id}/stop")
def stop_model_deployment(
    deployment_id: str,
) -> dict[str, Any]:
    """Unload the model and stop its deployment."""
    try:
        return runtime.stop_deployment(deployment_id)
    except Exception as exc:
        _handle_deployment_error(exc, "stop deployment")

@router.post("/{deployment_id}/predict")
def predict_model_deployment(
    deployment_id: str,
    request: PredictionRequest,
) -> dict[str, Any]:
    """Generate predictions using an active model deployment."""
    try:
        return inference.predict(
            deployment_id=deployment_id,
            records=request.records,
        )
    except Exception as exc:
        _handle_deployment_error(
            exc,
            "predict using model deployment",
        )

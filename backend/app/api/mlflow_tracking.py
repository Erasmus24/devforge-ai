import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query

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

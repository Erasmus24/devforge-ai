import logging

from fastapi import APIRouter, HTTPException

from app.models.ml_training import (
    ModelTrainingRequest,
    ModelTrainingResponse,
)
from app.services.dataset_service import DatasetError
from app.services.ml_training_service import train_model


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai/model-studio/training",
    tags=["Model Studio - Training"],
)


@router.post(
    "/execute",
    response_model=ModelTrainingResponse,
)
def execute_model_training(
    request: ModelTrainingRequest,
):
    """
    Train and evaluate a machine learning model.
    """

    try:
        return train_model(request)

    except DatasetError as exc:
        message = str(exc)

        status_code = (
            404 if "not found" in message.lower()
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc

    except Exception as exc:
        logger.exception(
            "Unexpected ML model training error."
        )

        raise HTTPException(
            status_code=500,
            detail="An unexpected model training error occurred.",
        ) from exc

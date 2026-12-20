
import logging

from fastapi import APIRouter, HTTPException

from app.models.preprocessing import (
    DatasetSplitResult,
    PreprocessingRequest,
    PreprocessingResult,
)
from app.services.dataset_service import DatasetError
from app.services.preprocessing_service import preprocess_dataset


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai/model-studio/preprocessing",
    tags=["Model Studio - Preprocessing"],
)


@router.post(
    "/execute",
    response_model=PreprocessingResult | DatasetSplitResult,
)
async def execute_preprocessing(
    request: PreprocessingRequest,
):
    """
    Execute a preprocessing operation on a dataset.
    """

    try:
        return preprocess_dataset(request)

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
            "Unexpected preprocessing execution error."
        )

        raise HTTPException(
            status_code=500,
            detail="An unexpected preprocessing error occurred.",
        ) from exc

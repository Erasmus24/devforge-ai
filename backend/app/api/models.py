import logging

from fastapi import APIRouter, HTTPException

from app.services.model_catalogue_service import (
    get_model_catalogue,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/models",
    tags=["Model Catalogue"],
)


@router.get("")
async def list_models():
    try:
        return get_model_catalogue()

    except Exception as error:
        logger.exception(
            "Failed to retrieve the model catalogue."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve the model catalogue.",
        ) from error

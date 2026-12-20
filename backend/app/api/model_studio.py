
import logging

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.models.dataset import (
    DatasetDeleteResponse,
    DatasetDetailResponse,
    DatasetListResponse,
    DatasetPreview,
    DatasetUploadResponse,
)
from app.services.dataset_service import (
    MAX_UPLOAD_SIZE,
    DatasetError,
    delete_dataset,
    get_dataset,
    get_dataset_preview,
    list_datasets,
    upload_dataset,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai/model-studio/datasets",
    tags=["Model Studio - Datasets"],
)


def handle_dataset_error(error: DatasetError) -> HTTPException:
    message = str(error)

    status_code = (
        404 if "not found" in message.lower()
        else 400
    )

    return HTTPException(
        status_code=status_code,
        detail=message,
    )


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=201,
)
async def upload_csv_dataset(
    file: UploadFile = File(...),
):
    """
    Upload and profile a CSV dataset.
    """

    try:
        filename = file.filename or "dataset.csv"

        content = await file.read(MAX_UPLOAD_SIZE + 1)

        result = upload_dataset(
            filename=filename,
            content=content,
        )

        return result

    except DatasetError as exc:
        raise handle_dataset_error(exc) from exc

    except Exception as exc:
        logger.exception("Unexpected dataset upload error.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during dataset upload.",
        ) from exc

    finally:
        await file.close()


@router.get(
    "/",
    response_model=DatasetListResponse,
)
async def get_datasets():
    """
    List all uploaded datasets.
    """

    try:
        datasets = list_datasets()

        return {
            "datasets": datasets,
            "total": len(datasets),
        }

    except Exception as exc:
        logger.exception("Could not retrieve datasets.")

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve datasets.",
        ) from exc


@router.get(
    "/{dataset_id}/preview",
    response_model=DatasetPreview,
)
async def preview_dataset(
    dataset_id: str,
    limit: int = Query(default=20, ge=1, le=100),
):
    """
    Preview rows from an uploaded dataset.
    """

    try:
        return get_dataset_preview(
            dataset_id=dataset_id,
            limit=limit,
        )

    except DatasetError as exc:
        raise handle_dataset_error(exc) from exc


@router.get(
    "/{dataset_id}",
    response_model=DatasetDetailResponse,
)
async def get_dataset_details(dataset_id: str):
    """
    Retrieve dataset metadata, profile and preview.
    """

    try:
        return get_dataset(dataset_id)

    except DatasetError as exc:
        raise handle_dataset_error(exc) from exc


@router.delete(
    "/{dataset_id}",
    response_model=DatasetDeleteResponse,
)
async def remove_dataset(dataset_id: str):
    """
    Delete an uploaded dataset.
    """

    try:
        return delete_dataset(dataset_id)

    except DatasetError as exc:
        raise handle_dataset_error(exc) from exc

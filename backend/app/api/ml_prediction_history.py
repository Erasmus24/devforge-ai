from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.services import ml_prediction_history_service as history


router = APIRouter(
    prefix="/api/ai/model-studio/predictions",
    tags=["Model Studio - Prediction History"],
)


@router.get("/")
def list_prediction_history(
    deployment_id: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """List prediction history with optional deployment filtering."""
    try:
        records = history.list_prediction_history(
            deployment_id=deployment_id,
            limit=limit,
            offset=offset,
        )

        return {
            "items": records,
            "count": len(records),
            "limit": limit,
            "offset": offset,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history.",
        ) from exc


@router.get("/{prediction_id}")
def get_prediction_history(
    prediction_id: str,
) -> dict[str, Any]:
    """Retrieve an individual prediction history record."""
    try:
        record = history.get_prediction_record(prediction_id)

        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Prediction history record not found.",
            )

        return record
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history.",
        ) from exc

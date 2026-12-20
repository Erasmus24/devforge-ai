import logging

from fastapi import APIRouter

from app.models.ml_pipeline import (
    PipelineExecutionRequest,
    PipelineExecutionResponse,
)
from app.services.ml_pipeline_service import execute_pipeline


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai/model-studio/pipeline",
    tags=["Model Studio - Pipeline"],
)


@router.post(
    "/execute",
    response_model=PipelineExecutionResponse,
)
def execute_ml_pipeline(
    request: PipelineExecutionRequest,
):
    """
    Validate and execute a connected machine learning pipeline.
    """

    return execute_pipeline(request)

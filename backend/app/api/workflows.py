
import logging

from fastapi import APIRouter, HTTPException, status

from app.models.workflow import (
    WorkflowDefinitionRequest,
    WorkflowSummary,
    WorkflowDetailResponse,
    WorkflowListResponse,
    WorkflowDeleteResponse,
    WorkflowExecuteRequest,
    WorkflowExecuteResponse,
    WorkflowGenerateRequest,
    WorkflowGenerateResponse,
)

from app.services.visual_workflow_store import (
    create_visual_workflow,
    update_visual_workflow,
    get_visual_workflow,
    list_visual_workflows,
    delete_visual_workflow,
    get_visual_workflow_runs,
)

from app.services.visual_workflow_service import (
    execute_visual_workflow,
    WorkflowValidationError,
)

from app.services.workflow_generation_service import (
    generate_workflow_from_description,
)


router = APIRouter(
    prefix="/api/ai/workflows",
    tags=["Visual Workflows"],
)

logger = logging.getLogger(__name__)


@router.post(
    "/generate",
    response_model=WorkflowGenerateResponse,
)
async def generate_workflow(
    request: WorkflowGenerateRequest,
):
    """Generate a workflow proposal from a natural-language description."""

    try:
        result = await generate_workflow_from_description(
            request.description
        )

        return WorkflowGenerateResponse(**result)

    except WorkflowValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Workflow generation failed")

        raise HTTPException(
            status_code=502,
            detail="Workflow generation failed. Please try again.",
        ) from error


@router.post(
    "",
    response_model=WorkflowDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_workflow(
    request: WorkflowDefinitionRequest,
):
    """Create and persist a visual workflow."""

    try:
        result = create_visual_workflow(
            name=request.name,
            nodes=request.nodes,
            edges=request.edges,
        )

        return WorkflowDetailResponse(**result)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Workflow creation failed")

        raise HTTPException(
            status_code=500,
            detail="Workflow could not be created.",
        ) from error


@router.get(
    "",
    response_model=WorkflowListResponse,
)
async def get_workflows():
    """Return all saved visual workflows."""

    try:
        workflows = list_visual_workflows()

        summaries = [
            WorkflowSummary(**workflow)
            for workflow in workflows
        ]

        return WorkflowListResponse(
            workflows=summaries,
            total_workflows=len(summaries),
        )

    except Exception as error:
        logger.exception("Workflow listing failed")

        raise HTTPException(
            status_code=500,
            detail="Workflows could not be retrieved.",
        ) from error


@router.get(
    "/{workflow_id}",
    response_model=WorkflowDetailResponse,
)
async def get_workflow(
    workflow_id: str,
):
    """Retrieve one saved visual workflow."""

    try:
        workflow = get_visual_workflow(workflow_id)

        if workflow is None:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found.",
            )

        return WorkflowDetailResponse(**workflow)

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Workflow retrieval failed")

        raise HTTPException(
            status_code=500,
            detail="Workflow could not be retrieved.",
        ) from error


@router.put(
    "/{workflow_id}",
    response_model=WorkflowDetailResponse,
)
async def update_workflow(
    workflow_id: str,
    request: WorkflowDefinitionRequest,
):
    """Update an existing visual workflow."""

    try:
        result = update_visual_workflow(
            workflow_id=workflow_id,
            name=request.name,
            nodes=request.nodes,
            edges=request.edges,
        )

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found.",
            )

        return WorkflowDetailResponse(**result)

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Workflow update failed")

        raise HTTPException(
            status_code=500,
            detail="Workflow could not be updated.",
        ) from error


@router.delete(
    "/{workflow_id}",
    response_model=WorkflowDeleteResponse,
)
async def delete_workflow(
    workflow_id: str,
):
    """Delete a workflow and its associated execution history."""

    try:
        deleted = delete_visual_workflow(workflow_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found.",
            )

        return WorkflowDeleteResponse(
            workflow_id=workflow_id,
            status="deleted",
        )

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Workflow deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Workflow could not be deleted.",
        ) from error


@router.post(
    "/{workflow_id}/execute",
    response_model=WorkflowExecuteResponse,
)
async def execute_workflow(
    workflow_id: str,
    request: WorkflowExecuteRequest,
):
    """Execute a saved visual workflow."""

    try:
        execute_kwargs = {
            "workflow_id": workflow_id,
            "input_text": request.input,
        }

        if "data" in request.model_fields_set:
            execute_kwargs["input_data"] = request.data

        result = await execute_visual_workflow(**execute_kwargs)

        return WorkflowExecuteResponse(**result)

    except WorkflowValidationError as error:
        message = str(error)

        if message == "Workflow was not found.":
            raise HTTPException(
                status_code=404,
                detail=message,
            ) from error

        raise HTTPException(
            status_code=400,
            detail=message,
        ) from error

    except Exception as error:
        logger.exception("Workflow execution failed")

        raise HTTPException(
            status_code=500,
            detail="Workflow execution could not be completed.",
        ) from error


@router.get(
    "/{workflow_id}/runs",
)
async def get_workflow_runs(
    workflow_id: str,
):
    """Return execution history for a saved workflow."""

    try:
        workflow = get_visual_workflow(workflow_id)

        if workflow is None:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found.",
            )

        runs = get_visual_workflow_runs(workflow_id)

        return {
            "workflow_id": workflow_id,
            "runs": runs,
            "total_runs": len(runs),
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Workflow execution history retrieval failed")

        raise HTTPException(
            status_code=500,
            detail="Workflow execution history could not be retrieved.",
        ) from error

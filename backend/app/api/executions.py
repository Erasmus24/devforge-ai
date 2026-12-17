
from fastapi import APIRouter, HTTPException, Query

from app.services.execution_store import (
    get_workflow_execution,
    list_workflow_executions,
    get_execution_analytics,
)

router = APIRouter(
    prefix="/api/executions",
    tags=["Execution History"],
)


@router.get("/")
async def get_execution_history(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """
    Retrieve workflow execution history.
    """

    executions = list_workflow_executions(
        limit=limit,
        offset=offset,
    )

    return {
        "total_returned": len(executions),
        "limit": limit,
        "offset": offset,
        "executions": executions,
    }


@router.get("/analytics")
async def get_execution_analytics_endpoint():
    """
    Retrieve aggregate workflow performance analytics.
    """

    return get_execution_analytics()


@router.get("/{workflow_id}")
async def get_execution_details(workflow_id: str):
    """
    Retrieve one workflow with its complete execution history.
    """

    execution = get_workflow_execution(workflow_id)

    if execution is None:
        raise HTTPException(
            status_code=404,
            detail="Workflow execution not found.",
        )

    return execution

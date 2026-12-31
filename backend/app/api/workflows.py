
import logging
from typing import Literal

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
    PaymentApprovalDecisionRequest,
    PaymentApprovalDetailResponse,
    PaymentApprovalListResponse,
)

from app.services.payment_approval_store import (
    create_payment_approval_request,
    get_payment_approval_request,
    list_payment_approval_requests,
    get_payment_approval_decisions,
    record_payment_approval_decision,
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
        if request.domain is None:
            result = await generate_workflow_from_description(
                request.description
            )
        else:
            result = await generate_workflow_from_description(
                request.description,
                domain=request.domain,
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
    "/payment-approvals",
    response_model=PaymentApprovalListResponse,
)
async def get_payment_approvals(
    status: Literal["pending", "approved", "rejected"] | None = None,
):
    """List payment approval requests, optionally filtered by status."""

    try:
        approval_requests = list_payment_approval_requests(status=status)

        return PaymentApprovalListResponse(
            approval_requests=approval_requests,
            total_requests=len(approval_requests),
        )

    except Exception as error:
        logger.exception("Payment approval listing failed")
        raise HTTPException(
            status_code=500,
            detail="Payment approval requests could not be retrieved.",
        ) from error


@router.get(
    "/payment-approvals/{request_id}",
    response_model=PaymentApprovalDetailResponse,
)
async def get_payment_approval(
    request_id: str,
):
    """Retrieve an approval request and its decision history."""

    try:
        approval_request = get_payment_approval_request(request_id)

        if approval_request is None:
            raise HTTPException(
                status_code=404,
                detail="Payment approval request not found.",
            )

        decisions = get_payment_approval_decisions(request_id)

        return PaymentApprovalDetailResponse(
            request=approval_request,
            decisions=decisions,
        )

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Payment approval retrieval failed")
        raise HTTPException(
            status_code=500,
            detail="Payment approval request could not be retrieved.",
        ) from error


@router.post(
    "/payment-approvals/{request_id}/decision",
    response_model=PaymentApprovalDetailResponse,
)
async def decide_payment_approval(
    request_id: str,
    request: PaymentApprovalDecisionRequest,
):
    """Record one explicit human approval or rejection decision."""

    try:
        approval_request = get_payment_approval_request(request_id)

        if approval_request is None:
            raise HTTPException(
                status_code=404,
                detail="Payment approval request not found.",
            )

        if approval_request["status"] != "pending":
            raise HTTPException(
                status_code=409,
                detail="This payment approval request has already been decided.",
            )

        updated_request = record_payment_approval_decision(
            request_id=request_id,
            decision=request.decision,
            reviewer_label=request.reviewer_label,
            reason=request.reason,
        )

        if updated_request is None:
            raise HTTPException(
                status_code=404,
                detail="Payment approval request not found.",
            )

        decisions = get_payment_approval_decisions(request_id)

        return PaymentApprovalDetailResponse(
            request=updated_request,
            decisions=decisions,
        )

    except HTTPException:
        raise

    except ValueError as error:
        message = str(error)

        if "not found" in message.lower():
            raise HTTPException(
                status_code=404,
                detail=message,
            ) from error

        raise HTTPException(
            status_code=409,
            detail=message,
        ) from error

    except Exception as error:
        logger.exception("Payment approval decision failed")
        raise HTTPException(
            status_code=500,
            detail="Payment approval decision could not be recorded.",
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

        approval_requests = []

        if result.get("status") == "completed":
            for node_result in result.get("node_results", []):
                if (
                    node_result.get("node_type") == "payment_approval"
                    and node_result.get("status") == "completed"
                    and node_result.get("has_output_data") is True
                ):
                    approval_output = node_result.get("output_data")

                    if (
                        not isinstance(approval_output, dict)
                        or not isinstance(approval_output.get("payment"), dict)
                    ):
                        raise RuntimeError(
                            "Payment Approval returned invalid structured payment data."
                        )

                    approval_request = create_payment_approval_request(
                        execution_id=result["execution_id"],
                        payment_details=approval_output["payment"],
                    )

                    if approval_request is None:
                        raise RuntimeError(
                            "Payment Approval request could not be retrieved after creation."
                        )

                    approval_requests.append(approval_request)

        result["approval_requests"] = approval_requests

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

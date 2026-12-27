
from typing import Any

from pydantic import BaseModel, Field


class WorkflowDefinitionRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    nodes: list[dict[str, Any]] = Field(
        min_length=2,
        max_length=50,
    )
    edges: list[dict[str, Any]] = Field(
        default_factory=list,
        max_length=100,
    )


class WorkflowSummary(BaseModel):
    workflow_id: str
    name: str
    node_count: int
    edge_count: int
    created_at: str
    updated_at: str


class WorkflowDetailResponse(BaseModel):
    workflow_id: str
    name: str
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    created_at: str
    updated_at: str


class WorkflowListResponse(BaseModel):
    workflows: list[WorkflowSummary]
    total_workflows: int


class WorkflowDeleteResponse(BaseModel):
    workflow_id: str
    status: str


class WorkflowExecuteRequest(BaseModel):
    input: str = Field(min_length=1, max_length=12000)


class WorkflowNodeExecutionResult(BaseModel):
    node_id: str
    node_type: str
    status: str
    output: str = ""
    duration_seconds: float = 0.0
    error: str | None = None
    selected_branch: str | None = None
    skip_reason: str | None = None


class WorkflowExecuteResponse(BaseModel):
    execution_id: str
    workflow_id: str
    status: str
    output: str = ""
    node_results: list[WorkflowNodeExecutionResult] = Field(
        default_factory=list
    )
    error: str | None = None
    duration_seconds: float = 0.0

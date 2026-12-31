from typing import Any, Literal

from pydantic import BaseModel, Field, JsonValue, model_validator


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
    input: str | None = Field(
        default=None,
        min_length=1,
        max_length=12000,
    )
    data: JsonValue = None

    @model_validator(mode="after")
    def require_input_or_data(self):
        if self.input is None and "data" not in self.model_fields_set:
            raise ValueError("Either input or data must be provided.")
        return self


class WorkflowNodeExecutionResult(BaseModel):
    node_id: str
    node_type: str
    status: str
    output: str = ""
    output_data: JsonValue = None
    has_output_data: bool = False
    duration_seconds: float = 0.0
    error: str | None = None
    selected_branch: str | None = None
    skip_reason: str | None = None


class PaymentApprovalRequestResponse(BaseModel):
    request_id: str
    execution_id: str
    payment_details: dict[str, Any]
    status: Literal["pending", "approved", "rejected"]
    created_at: str
    updated_at: str


class PaymentApprovalDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewer_label: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_reviewer_details(self):
        if not self.reviewer_label.strip():
            raise ValueError("A reviewer label is required.")
        if not self.reason.strip():
            raise ValueError("A decision reason is required.")
        return self


class PaymentApprovalDecisionResponse(BaseModel):
    decision_id: str
    request_id: str
    decision: Literal["approved", "rejected"]
    reviewer_label: str
    reviewer_identity_verified: bool
    reason: str
    decided_at: str


class PaymentApprovalDetailResponse(BaseModel):
    request: PaymentApprovalRequestResponse
    decisions: list[PaymentApprovalDecisionResponse] = Field(
        default_factory=list
    )


class PaymentApprovalListResponse(BaseModel):
    approval_requests: list[PaymentApprovalRequestResponse] = Field(
        default_factory=list
    )
    total_requests: int

class WorkflowExecuteResponse(BaseModel):
    execution_id: str
    workflow_id: str
    status: str
    output: str = ""
    output_data: JsonValue = None
    has_output_data: bool = False
    node_results: list[WorkflowNodeExecutionResult] = Field(
        default_factory=list
    )
    error: str | None = None
    duration_seconds: float = 0.0
    approval_requests: list[PaymentApprovalRequestResponse] = Field(default_factory=list)


class WorkflowGenerateRequest(BaseModel):
    description: str = Field(
        min_length=10,
        max_length=4000,
    )

    domain: Literal[
        "customer_support",
        "finance",
        "human_resources",
        "software_engineering",
        "business_automation",
    ] | None = None

    @model_validator(mode="after")
    def validate_description(self):
        if not self.description.strip():
            raise ValueError("A workflow description is required.")
        return self


class WorkflowGenerateResponse(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    nodes: list[dict[str, Any]] = Field(
        min_length=2,
        max_length=20,
    )
    edges: list[dict[str, Any]] = Field(
        default_factory=list,
        max_length=40,
    )

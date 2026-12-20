from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PipelineNodeData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str = Field(min_length=1, max_length=50)
    label: str = Field(default="Pipeline Node", max_length=120)
    description: str = Field(default="", max_length=500)
    category: str = Field(default="", max_length=80)
    config: dict[str, Any] = Field(default_factory=dict)


class PipelineNodeInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=120)
    type: str = Field(default="mlNode", max_length=50)
    data: PipelineNodeData


class PipelineEdgeInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=120)
    source: str = Field(min_length=1, max_length=120)
    target: str = Field(min_length=1, max_length=120)


class PipelineExecutionRequest(BaseModel):
    dataset_id: str = Field(min_length=1)
    nodes: list[PipelineNodeInput] = Field(min_length=1, max_length=50)
    edges: list[PipelineEdgeInput] = Field(default_factory=list, max_length=100)


class PipelineNodeResult(BaseModel):
    node_id: str
    node_type: str
    label: str
    status: Literal["completed", "failed", "skipped"]
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime | None = None
    completed_at: datetime | None = None


class PipelineExecutionResponse(BaseModel):
    execution_id: str
    status: Literal["completed", "failed"]
    dataset_id: str
    execution_order: list[str]
    node_results: list[PipelineNodeResult]
    logs: list[str]
    model: dict[str, Any] | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime
    completed_at: datetime
    message: str

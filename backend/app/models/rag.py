
from typing import Any

from pydantic import BaseModel, Field


class KnowledgeIndexRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500000)
    source: str = Field(min_length=1, max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)
    document_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
    )


class KnowledgeIndexResponse(BaseModel):
    document_id: str
    source: str
    chunks_created: int
    status: str


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)
    n_results: int = Field(default=5, ge=1, le=20)


class KnowledgeSearchResult(BaseModel):
    id: str
    content: str
    metadata: dict[str, Any]
    distance: float


class KnowledgeSearchResponse(BaseModel):
    query: str
    results: list[KnowledgeSearchResult]
    total_results: int


class KnowledgeDeleteResponse(BaseModel):
    document_id: str
    chunks_deleted: int
    status: str


class KnowledgeStatsResponse(BaseModel):
    collection: str
    total_chunks: int
    storage_directory: str

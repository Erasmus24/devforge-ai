
from typing import Any

from pydantic import BaseModel, Field


class DatasetColumnProfile(BaseModel):
    name: str
    data_type: str
    total_values: int
    non_null_values: int
    missing_values: int
    missing_percentage: float
    unique_values: int
    sample_values: list[str] = Field(default_factory=list)
    statistics: dict[str, Any] | None = None


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    duplicate_rows: int
    memory_usage_bytes: int
    columns: list[DatasetColumnProfile]


class DatasetPreview(BaseModel):
    columns: list[str]
    rows: list[dict[str, Any]]
    returned_rows: int
    total_rows: int


class DatasetUploadResponse(BaseModel):
    dataset_id: str
    filename: str
    created_at: str
    file_size_bytes: int
    profile: DatasetProfile


class DatasetDetailResponse(DatasetUploadResponse):
    preview: DatasetPreview


class DatasetListResponse(BaseModel):
    datasets: list[DatasetUploadResponse]
    total: int


class DatasetDeleteResponse(BaseModel):
    dataset_id: str
    message: str

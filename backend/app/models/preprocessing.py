
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


PreprocessingOperation = Literal[
    "handle_missing",
    "remove_duplicates",
    "encode_features",
    "scale_features",
    "train_test_split",
]


class PreprocessingRequest(BaseModel):
    dataset_id: str = Field(
        min_length=1,
        description="ID of the source dataset.",
    )

    operation: PreprocessingOperation

    columns: list[str] = Field(
        default_factory=list,
        description="Columns affected by the operation. Empty means all applicable columns.",
    )

    strategy: Literal[
        "mean",
        "median",
        "mode",
        "drop_rows",
        "one_hot",
        "label",
        "standard",
        "minmax",
    ] | None = None

    test_size: float = Field(
        default=0.2,
        gt=0.0,
        lt=1.0,
        description="Proportion reserved for testing.",
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=2147483647,
    )

    @model_validator(mode="after")
    def validate_operation_settings(self):
        strategy_requirements = {
            "handle_missing": {"mean", "median", "mode", "drop_rows"},
            "encode_features": {"one_hot", "label"},
            "scale_features": {"standard", "minmax"},
        }

        required = strategy_requirements.get(self.operation)

        if required and self.strategy not in required:
            raise ValueError(
                f"Operation '{self.operation}' requires one of: "
                f"{', '.join(sorted(required))}."
            )

        if self.operation in {
            "remove_duplicates",
            "train_test_split",
        } and self.strategy is not None:
            raise ValueError(
                f"Operation '{self.operation}' does not accept a strategy."
            )

        return self


class PreprocessingResult(BaseModel):
    source_dataset_id: str
    dataset_id: str
    operation: str
    filename: str
    created_at: str
    profile: dict[str, Any]
    preview: dict[str, Any]
    message: str


class DatasetSplitResult(BaseModel):
    source_dataset_id: str
    train_dataset_id: str
    test_dataset_id: str
    operation: str = "train_test_split"
    train_rows: int
    test_rows: int
    created_at: str
    message: str

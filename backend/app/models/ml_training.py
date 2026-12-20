from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


MLTask = Literal["classification", "regression"]

MLAlgorithm = Literal[
    "random_forest",
    "logistic_regression",
    "decision_tree",
    "linear_regression",
]


class ModelTrainingRequest(BaseModel):
    dataset_id: str = Field(
        min_length=1,
        description="ID of the dataset used for model training.",
    )

    task: MLTask

    algorithm: MLAlgorithm = "random_forest"

    target_column: str = Field(
        min_length=1,
        max_length=200,
    )

    test_size: float = Field(
        default=0.2,
        gt=0.0,
        lt=0.5,
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=2147483647,
    )

    model_name: str = Field(
        default="devforge-model",
        min_length=1,
        max_length=80,
    )

    @field_validator("target_column", "model_name")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @field_validator("algorithm")
    @classmethod
    def validate_algorithm_for_task(cls, value, info):
        task = info.data.get("task")

        classification_algorithms = {
            "random_forest",
            "logistic_regression",
            "decision_tree",
        }

        regression_algorithms = {
            "random_forest",
            "linear_regression",
            "decision_tree",
        }

        allowed = (
            classification_algorithms
            if task == "classification"
            else regression_algorithms
        )

        if value not in allowed:
            raise ValueError(
                f"Algorithm '{value}' is not supported "
                f"for task '{task}'."
            )

        return value


class ModelTrainingResponse(BaseModel):
    model_id: str
    model_name: str
    task: str
    algorithm: str
    target_column: str

    train_rows: int
    test_rows: int

    feature_columns: list[str]

    metrics: dict[str, Any]

    artifact_filename: str
    created_at: datetime

    message: str

    # MLflow experiment tracking and model registry information.
    mlflow_run_id: str | None = None
    mlflow_model_uri: str | None = None
    registered_model_name: str | None = None
    registered_model_version: str | None = None
    mlflow_tracking_status: Literal["logged", "failed"] = "failed"
    mlflow_tracking_error: str | None = None

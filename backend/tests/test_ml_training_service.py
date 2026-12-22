import json

import joblib
import numpy as np
import pandas as pd
import pytest

from app.models.ml_training import ModelTrainingRequest
from app.services.dataset_service import DatasetError
from app.services import ml_training_service


@pytest.fixture
def training_environment(tmp_path, monkeypatch):
    rows = 60

    dataframe = pd.DataFrame({
        "age": list(range(20, 20 + rows)),
        "income": [30000 + index * 1500 for index in range(rows)],
        "city": [
            "Johannesburg" if index % 2 == 0 else "Pretoria"
            for index in range(rows)
        ],
        "churn": [index % 2 for index in range(rows)],
    })

    regression_dataframe = dataframe.copy()
    regression_dataframe["sales"] = (
        regression_dataframe["age"] * 125
        + regression_dataframe["income"] * 0.15
    )

    regression_dataframe = regression_dataframe.drop(
        columns=["churn"]
    )

    monkeypatch.setattr(
        ml_training_service,
        "MODEL_STORAGE",
        tmp_path / "models",
    )

    monkeypatch.setattr(
        ml_training_service,
        "_load_dataframe",
        lambda dataset_id: (
            regression_dataframe.copy()
            if dataset_id == "regression-dataset"
            else dataframe.copy()
        ),
    )

    # Keep existing training tests independent of the real MLflow database.
    monkeypatch.setattr(
        ml_training_service,
        "log_training_run",
        lambda **kwargs: {
            "run_id": "test-mlflow-run-id",
            "model_uri": "models:/test-model/1",
            "registered_model_name": kwargs["model_name"],
            "registered_model_version": "1",
        },
    )

    return dataframe, regression_dataframe


def test_classification_training_and_model_persistence(
    training_environment,
):
    request = ModelTrainingRequest(
        dataset_id="classification-dataset",
        task="classification",
        algorithm="random_forest",
        target_column="churn",
        model_name="Customer Churn Model",
    )

    result = ml_training_service.train_model(request)

    assert result.task == "classification"
    assert result.algorithm == "random_forest"
    assert result.model_name == "Customer-Churn-Model"
    assert result.train_rows + result.test_rows == 60

    assert "accuracy" in result.metrics
    assert "precision_weighted" in result.metrics
    assert "recall_weighted" in result.metrics
    assert "f1_weighted" in result.metrics
    assert "confusion_matrix" in result.metrics

    assert result.model_id
    assert result.artifact_filename == "model.joblib"

    model_directory = (
        ml_training_service.MODEL_STORAGE / result.model_id
    )

    artifact_path = model_directory / "model.joblib"
    metadata_path = model_directory / "metadata.json"

    assert artifact_path.exists()
    assert metadata_path.exists()

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["task"] == "classification"
    assert metadata["target_column"] == "churn"

    baseline_path = model_directory / "drift_baseline.json"

    assert baseline_path.exists()

    baseline = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )

    assert baseline["schema_version"] == 1
    assert baseline["model_id"] == result.model_id
    assert baseline["training_rows"] == result.train_rows
    assert baseline["feature_columns"] == [
        "age",
        "income",
        "city",
    ]

    assert "churn" not in baseline["features"]

    age_baseline = baseline["features"]["age"]

    assert age_baseline["feature_type"] == "numeric"
    assert sum(age_baseline["bin_counts"]) == result.train_rows
    assert sum(age_baseline["bin_proportions"]) == pytest.approx(1.0)
    assert age_baseline["missing_count"] == 0
    assert age_baseline["invalid_numeric_count"] == 0

    city_baseline = baseline["features"]["city"]

    assert city_baseline["feature_type"] == "categorical"
    assert sum(city_baseline["category_counts"].values()) == (
        result.train_rows
    )
    assert sum(
        city_baseline["category_proportions"].values()
    ) == pytest.approx(1.0)

    saved_model = joblib.load(artifact_path)

    predictions = saved_model.predict(
        pd.DataFrame({
            "age": [30, 40],
            "income": [45000, 60000],
            "city": ["Johannesburg", "Pretoria"],
        })
    )

    assert len(predictions) == 2


def test_regression_training_and_metrics(
    training_environment,
):
    request = ModelTrainingRequest(
        dataset_id="regression-dataset",
        task="regression",
        algorithm="linear_regression",
        target_column="sales",
    )

    result = ml_training_service.train_model(request)

    assert result.task == "regression"
    assert result.algorithm == "linear_regression"
    assert result.train_rows + result.test_rows == 60

    assert "mae" in result.metrics
    assert "rmse" in result.metrics
    assert "r2" in result.metrics

    assert result.metrics["mae"] >= 0
    assert result.metrics["rmse"] >= 0
    assert np.isfinite(result.metrics["r2"])

    artifact_path = (
        ml_training_service.MODEL_STORAGE
        / result.model_id
        / result.artifact_filename
    )

    assert artifact_path.exists()

    saved_model = joblib.load(artifact_path)

    predictions = saved_model.predict(
        pd.DataFrame({
            "age": [30, 40],
            "income": [45000, 60000],
            "city": ["Johannesburg", "Pretoria"],
        })
    )

    assert len(predictions) == 2


def test_training_rejects_unknown_target_column(
    training_environment,
):
    request = ModelTrainingRequest(
        dataset_id="classification-dataset",
        task="classification",
        target_column="unknown_column",
    )

    with pytest.raises(
        DatasetError,
        match="was not found",
    ):
        ml_training_service.train_model(request)


def test_training_rejects_single_class_classification(
    training_environment,
):
    dataframe, _ = training_environment

    dataframe["churn"] = 1

    original_loader = ml_training_service._load_dataframe

    ml_training_service._load_dataframe = (
        lambda dataset_id: dataframe.copy()
    )

    try:
        request = ModelTrainingRequest(
            dataset_id="classification-dataset",
            task="classification",
            target_column="churn",
        )

        with pytest.raises(
            DatasetError,
            match="at least two target classes",
        ):
            ml_training_service.train_model(request)

    finally:
        ml_training_service._load_dataframe = original_loader


def test_training_rejects_non_numeric_regression_target(
    training_environment,
):
    request = ModelTrainingRequest(
        dataset_id="classification-dataset",
        task="regression",
        algorithm="linear_regression",
        target_column="city",
    )

    with pytest.raises(
        DatasetError,
        match="numeric target",
    ):
        ml_training_service.train_model(request)


def test_drift_baseline_limits_categorical_cardinality():
    dataframe = pd.DataFrame({
        "customer_reference": [
            f"customer-{index}"
            for index in range(75)
        ]
    })

    baseline = ml_training_service._build_drift_baseline(
        training_features=dataframe,
        model_id="test-model-id",
        created_at=pd.Timestamp(
            "2026-01-01T00:00:00Z"
        ).to_pydatetime(),
    )

    feature = baseline["features"]["customer_reference"]

    assert feature["feature_type"] == "categorical"
    assert len(feature["category_counts"]) == 50
    assert feature["other_count"] == 25
    assert feature["other_proportion"] == pytest.approx(25 / 75)

    total_proportion = (
        sum(feature["category_proportions"].values())
        + feature["other_proportion"]
    )

    assert total_proportion == pytest.approx(1.0)

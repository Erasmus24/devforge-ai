import json
import logging
import re
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.models.ml_training import (
    ModelTrainingRequest,
    ModelTrainingResponse,
)
from app.services.dataset_service import DatasetError
from app.services.preprocessing_service import _load_dataframe


logger = logging.getLogger(__name__)

MODEL_STORAGE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "model_studio"
    / "models"
)


def ensure_model_storage() -> None:
    MODEL_STORAGE.mkdir(parents=True, exist_ok=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def _build_estimator(
    task: str,
    algorithm: str,
    random_state: int,
):
    if task == "classification":
        if algorithm == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=1,
            )

        if algorithm == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                random_state=random_state,
            )

        if algorithm == "decision_tree":
            return DecisionTreeClassifier(
                random_state=random_state,
            )

    if task == "regression":
        if algorithm == "random_forest":
            return RandomForestRegressor(
                n_estimators=100,
                random_state=random_state,
                n_jobs=1,
            )

        if algorithm == "linear_regression":
            return LinearRegression()

        if algorithm == "decision_tree":
            return DecisionTreeRegressor(
                random_state=random_state,
            )

    raise DatasetError(
        f"Unsupported algorithm '{algorithm}' for task '{task}'."
    )


def _build_pipeline(
    dataframe: pd.DataFrame,
    estimator,
) -> Pipeline:
    numeric_columns = dataframe.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in dataframe.columns
        if column not in numeric_columns
    ]

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise DatasetError(
            "The dataset does not contain usable feature columns."
        )

    preprocessing = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator),
    ])


def _classification_metrics(
    actual,
    predicted,
    classes,
) -> dict[str, Any]:
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=classes,
    )

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision_weighted": float(
            precision_score(
                actual,
                predicted,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                actual,
                predicted,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                actual,
                predicted,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": matrix.tolist(),
        "class_labels": [str(value) for value in classes],
    }


def _regression_metrics(
    actual,
    predicted,
) -> dict[str, Any]:
    return {
        "mae": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "r2": float(
            r2_score(actual, predicted)
        ),
    }


def _safe_model_name(name: str) -> str:
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "-",
        name.strip(),
    ).strip("-")

    return safe_name[:80] or "devforge-model"


def train_model_on_dataframe(
    request: ModelTrainingRequest,
    dataframe: pd.DataFrame,
) -> ModelTrainingResponse:
    """
    Train and persist a model using an in-memory DataFrame.

    Preprocessing is fitted inside the training pipeline, preventing
    test-set information from leaking into training transformations.
    The supplied DataFrame is copied and never modified in place.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise DatasetError("A valid pandas DataFrame is required.")

    dataframe = dataframe.copy(deep=True)

    if dataframe.empty:
        raise DatasetError("The training dataset is empty.")

    if dataframe.columns.duplicated().any():
        raise DatasetError(
            "The dataset contains duplicate column names."
        )

    if request.target_column not in dataframe.columns:
        raise DatasetError(
            f"Target column '{request.target_column}' was not found."
        )

    dataframe = dataframe.dropna(
        subset=[request.target_column]
    ).copy()

    if len(dataframe) < 4:
        raise DatasetError(
            "At least four rows with a target value are required."
        )

    target = dataframe[request.target_column]

    if request.task == "classification":
        if target.nunique() < 2:
            raise DatasetError(
                "Classification requires at least two target classes."
            )

        if target.nunique() > 100:
            raise DatasetError(
                "Classification supports a maximum of 100 target classes."
            )

    if request.task == "regression":
        if not pd.api.types.is_numeric_dtype(target):
            raise DatasetError(
                "Regression requires a numeric target column."
            )

        if target.nunique() < 2:
            raise DatasetError(
                "Regression requires at least two distinct target values."
            )

    feature_columns = [
        column
        for column in dataframe.columns
        if column != request.target_column
    ]

    if not feature_columns:
        raise DatasetError(
            "At least one feature column is required."
        )

    features = dataframe[feature_columns].copy()

    for column in features.columns:
        if (
            pd.api.types.is_datetime64_any_dtype(features[column])
        ):
            features[column] = features[column].astype(str)

    if features.isna().all(axis=0).all():
        raise DatasetError(
            "All feature columns contain missing values."
        )

    target = target.copy()

    if request.task == "classification":
        class_counts = target.value_counts()
        class_count = len(class_counts)

        test_rows = int(np.ceil(
            len(dataframe) * request.test_size
        ))
        train_rows = len(dataframe) - test_rows

        stratify = None

        if (
            class_counts.min() >= 2
            and test_rows >= class_count
            and train_rows >= class_count
        ):
            stratify = target

    else:
        test_rows = int(np.ceil(
            len(dataframe) * request.test_size
        ))
        train_rows = len(dataframe) - test_rows
        stratify = None

    if test_rows < 2 or train_rows < 2:
        raise DatasetError(
            "The selected test size must leave at least "
            "two training rows and two testing rows."
        )

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=request.test_size,
            random_state=request.random_state,
            shuffle=True,
            stratify=stratify,
        )
    except ValueError as exc:
        raise DatasetError(
            f"The dataset could not be split: {exc}"
        ) from exc

    if request.task == "classification":
        if y_train.nunique() < 2:
            raise DatasetError(
                "The training split contains fewer than two classes."
            )

    estimator = _build_estimator(
        request.task,
        request.algorithm,
        request.random_state,
    )

    pipeline = _build_pipeline(
        x_train,
        estimator,
    )

    try:
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
    except Exception as exc:
        logger.exception("Model training failed.")
        raise DatasetError(
            f"Model training failed: {exc}"
        ) from exc

    if request.task == "classification":
        metrics = _classification_metrics(
            y_test,
            predictions,
            pipeline.named_steps["model"].classes_,
        )
    else:
        metrics = _regression_metrics(
            y_test,
            predictions,
        )

    model_id = str(uuid.uuid4())
    model_name = _safe_model_name(request.model_name)

    model_directory = MODEL_STORAGE / model_id
    model_directory.mkdir(parents=True, exist_ok=False)

    artifact_filename = "model.joblib"
    artifact_path = model_directory / artifact_filename

    created_at = datetime.now(timezone.utc)

    metadata = {
        "model_id": model_id,
        "model_name": model_name,
        "task": request.task,
        "algorithm": request.algorithm,
        "target_column": request.target_column,
        "feature_columns": feature_columns,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "metrics": _json_safe(metrics),
        "artifact_filename": artifact_filename,
        "created_at": created_at.isoformat(),
    }

    try:
        joblib.dump(pipeline, artifact_path)

        metadata_path = model_directory / "metadata.json"
        metadata_path.write_text(
            json.dumps(
                _json_safe(metadata),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    except Exception as exc:
        import shutil

        shutil.rmtree(model_directory, ignore_errors=True)

        logger.exception("Could not save trained model.")
        raise DatasetError(
            "The trained model could not be saved."
        ) from exc

    return ModelTrainingResponse(
        model_id=model_id,
        model_name=model_name,
        task=request.task,
        algorithm=request.algorithm,
        target_column=request.target_column,
        train_rows=len(x_train),
        test_rows=len(x_test),
        feature_columns=feature_columns,
        metrics=_json_safe(metrics),
        artifact_filename=artifact_filename,
        created_at=created_at,
        message="Model trained and saved successfully.",
    )



def train_model(
    request: ModelTrainingRequest,
) -> ModelTrainingResponse:
    """
    Load a stored dataset and train a model.

    Preserves the standalone Model Studio training API.
    """

    try:
        dataframe = _load_dataframe(request.dataset_id)
    except DatasetError:
        raise
    except Exception as exc:
        logger.exception("Could not load training dataset.")
        raise DatasetError(
            "The training dataset could not be loaded."
        ) from exc

    return train_model_on_dataframe(request, dataframe)

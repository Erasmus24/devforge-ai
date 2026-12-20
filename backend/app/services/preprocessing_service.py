
import json
import logging
import shutil
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    StandardScaler,
)

from app.models.preprocessing import (
    DatasetSplitResult,
    PreprocessingRequest,
)
from app.services.dataset_service import (
    DATASET_STORAGE,
    DatasetError,
    _profile_dataframe,
    _read_dataframe,
)


logger = logging.getLogger(__name__)

PROCESSED_STORAGE = DATASET_STORAGE.parent / "processed"

MAX_PROCESSED_COLUMNS = 200


def ensure_processed_storage() -> None:
    PROCESSED_STORAGE.mkdir(parents=True, exist_ok=True)


def _validate_dataset_id(dataset_id: str) -> None:
    try:
        uuid.UUID(dataset_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise DatasetError("Invalid dataset ID.") from exc


def _processed_directory(dataset_id: str) -> Path:
    _validate_dataset_id(dataset_id)
    return PROCESSED_STORAGE / dataset_id


def _load_dataframe(dataset_id: str) -> pd.DataFrame:
    """
    Load either an original dataset or a processed dataset.
    """

    _validate_dataset_id(dataset_id)

    processed_directory = _processed_directory(dataset_id)
    processed_csv = processed_directory / "dataset.csv"

    if processed_csv.exists():
        try:
            return pd.read_csv(processed_csv)
        except Exception as exc:
            logger.exception("Could not read processed dataset.")
            raise DatasetError(
                "Processed dataset could not be read."
            ) from exc

    return _read_dataframe(dataset_id)


def _validate_columns(
    df: pd.DataFrame,
    columns: list[str],
    default_numeric: bool = False,
) -> list[str]:
    if len(columns) != len(set(columns)):
        raise DatasetError(
            "Duplicate column selections are not allowed."
        )

    if columns:
        missing = [
            column for column in columns
            if column not in df.columns
        ]

        if missing:
            raise DatasetError(
                f"Unknown columns: {', '.join(missing)}."
            )

        return columns

    if default_numeric:
        return [
            column
            for column in df.columns
            if pd.api.types.is_numeric_dtype(df[column])
        ]

    return list(df.columns)


def _save_processed_dataset(
    df: pd.DataFrame,
    source_dataset_id: str,
    operation: str,
    filename: str,
) -> dict[str, Any]:
    """
    Store a processed dataset independently of its source.
    """

    if df.empty:
        raise DatasetError(
            "The operation produced an empty dataset."
        )

    if len(df.columns) == 0:
        raise DatasetError(
            "The operation produced a dataset without columns."
        )

    if len(df.columns) > MAX_PROCESSED_COLUMNS:
        raise DatasetError(
            "The processed dataset exceeds the 200-column limit."
        )

    ensure_processed_storage()

    dataset_id = str(uuid.uuid4())
    directory = _processed_directory(dataset_id)

    directory.mkdir(parents=True, exist_ok=False)

    safe_filename = Path(filename).name

    if not safe_filename.lower().endswith(".csv"):
        safe_filename = f"{safe_filename}.csv"

    created_at = datetime.now(timezone.utc).isoformat()

    try:
        csv_path = directory / "dataset.csv"

        df.to_csv(csv_path, index=False)

        metadata = {
            "dataset_id": dataset_id,
            "source_dataset_id": source_dataset_id,
            "operation": operation,
            "filename": f"processed_{safe_filename}",
            "created_at": created_at,
            "file_size_bytes": csv_path.stat().st_size,
            "profile": _profile_dataframe(df),
        }

        (directory / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        return metadata

    except Exception as exc:
        shutil.rmtree(directory, ignore_errors=True)

        logger.exception(
            "Could not save processed dataset."
        )

        raise DatasetError(
            "Processed dataset could not be saved."
        ) from exc


def _build_preview(
    df: pd.DataFrame,
    limit: int = 20,
) -> dict[str, Any]:
    preview_df = df.head(limit).astype(object)

    preview_df = preview_df.where(
        pd.notna(preview_df),
        None,
    )

    return {
        "columns": [str(column) for column in df.columns],
        "rows": preview_df.to_dict(orient="records"),
        "returned_rows": len(preview_df),
        "total_rows": len(df),
    }


def _result(
    metadata: dict[str, Any],
    source_dataset_id: str,
    operation: str,
    df: pd.DataFrame,
    message: str,
) -> dict[str, Any]:
    return {
        "source_dataset_id": source_dataset_id,
        "dataset_id": metadata["dataset_id"],
        "operation": operation,
        "filename": metadata["filename"],
        "created_at": metadata["created_at"],
        "profile": metadata["profile"],
        "preview": _build_preview(df),
        "message": message,
    }


def _handle_missing_values(
    df: pd.DataFrame,
    columns: list[str],
    strategy: str,
) -> pd.DataFrame:
    result = df.copy()

    if strategy == "drop_rows":
        return result.dropna(
            subset=columns
        ).reset_index(drop=True)

    for column in columns:
        if not result[column].isna().any():
            continue

        if strategy in {"mean", "median"}:
            if not pd.api.types.is_numeric_dtype(result[column]):
                raise DatasetError(
                    f"Column '{column}' must be numeric "
                    f"for {strategy} imputation."
                )

            value = (
                result[column].mean()
                if strategy == "mean"
                else result[column].median()
            )

            if pd.isna(value):
                raise DatasetError(
                    f"Column '{column}' has no usable "
                    "values for imputation."
                )

            result[column] = result[column].fillna(value)

        elif strategy == "mode":
            modes = result[column].mode(dropna=True)

            if modes.empty:
                raise DatasetError(
                    f"Column '{column}' has no usable "
                    "values for mode imputation."
                )

            result[column] = result[column].fillna(
                modes.iloc[0]
            )

    return result


def _remove_duplicates(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    return (
        df.drop_duplicates(subset=columns)
        .reset_index(drop=True)
    )


def _encode_features(
    df: pd.DataFrame,
    columns: list[str],
    strategy: str,
) -> pd.DataFrame:
    result = df.copy()

    for column in columns:
        if strategy == "one_hot":
            encoded = pd.get_dummies(
                result[column],
                prefix=column,
                dummy_na=result[column].isna().any(),
                dtype=int,
            )

            result = result.drop(columns=[column])

            result = pd.concat(
                [result, encoded],
                axis=1,
            )

        elif strategy == "label":
            values = (
                result[column]
                .astype("string")
                .fillna("__MISSING__")
                .astype(str)
            )

            encoder = LabelEncoder()

            result[column] = encoder.fit_transform(values)

    return result


def _scale_features(
    df: pd.DataFrame,
    columns: list[str],
    strategy: str,
) -> pd.DataFrame:
    result = df.copy()

    for column in columns:
        if not pd.api.types.is_numeric_dtype(result[column]):
            raise DatasetError(
                f"Column '{column}' must be numeric for scaling."
            )

        if result[column].isna().any():
            raise DatasetError(
                f"Column '{column}' contains missing values. "
                "Handle missing values before scaling."
            )

    scaler = (
        StandardScaler()
        if strategy == "standard"
        else MinMaxScaler()
    )

    result[columns] = scaler.fit_transform(
        result[columns]
    )

    return result


def preprocess_dataset(
    request: PreprocessingRequest,
) -> dict[str, Any] | DatasetSplitResult:
    """
    Execute a configured preprocessing operation.

    The source dataset is never modified.
    """

    df = _load_dataframe(request.dataset_id)

    if df.empty:
        raise DatasetError("The source dataset is empty.")

    operation = request.operation

    if operation == "handle_missing":
        columns = _validate_columns(
            df,
            request.columns,
        )

        result_df = _handle_missing_values(
            df,
            columns,
            request.strategy,
        )

        message = (
            f"Missing-value handling completed using "
            f"'{request.strategy}'."
        )

    elif operation == "remove_duplicates":
        columns = _validate_columns(
            df,
            request.columns,
        )

        result_df = _remove_duplicates(
            df,
            columns,
        )

        removed = len(df) - len(result_df)

        message = (
            f"Duplicate removal completed. "
            f"{removed} rows removed."
        )

    elif operation == "encode_features":
        columns = _validate_columns(
            df,
            request.columns,
        )

        result_df = _encode_features(
            df,
            columns,
            request.strategy,
        )

        message = (
            f"Feature encoding completed using "
            f"'{request.strategy}'."
        )

    elif operation == "scale_features":
        columns = _validate_columns(
            df,
            request.columns,
            default_numeric=True,
        )

        if not columns:
            raise DatasetError(
                "No numeric columns are available for scaling."
            )

        result_df = _scale_features(
            df,
            columns,
            request.strategy,
        )

        message = (
            f"Feature scaling completed using "
            f"'{request.strategy}'."
        )

    elif operation == "train_test_split":
        if len(df) < 2:
            raise DatasetError(
                "At least two rows are required for train/test splitting."
            )

        train_df, test_df = train_test_split(
            df,
            test_size=request.test_size,
            random_state=request.random_state,
            shuffle=True,
        )

        train_metadata = _save_processed_dataset(
            train_df.reset_index(drop=True),
            request.dataset_id,
            "train_split",
            "train.csv",
        )

        try:
            test_metadata = _save_processed_dataset(
                test_df.reset_index(drop=True),
                request.dataset_id,
                "test_split",
                "test.csv",
            )
        except Exception:
            shutil.rmtree(
                _processed_directory(
                    train_metadata["dataset_id"]
                ),
                ignore_errors=True,
            )
            raise

        return DatasetSplitResult(
            source_dataset_id=request.dataset_id,
            train_dataset_id=train_metadata["dataset_id"],
            test_dataset_id=test_metadata["dataset_id"],
            train_rows=len(train_df),
            test_rows=len(test_df),
            created_at=datetime.now(timezone.utc).isoformat(),
            message="Train/test split completed successfully.",
        )

    else:
        raise DatasetError(
            f"Unsupported preprocessing operation: {operation}."
        )

    if result_df.empty:
        raise DatasetError(
            "The operation produced an empty dataset."
        )

    if len(result_df.columns) > MAX_PROCESSED_COLUMNS:
        raise DatasetError(
            "The processed dataset exceeds the 200-column limit."
        )

    metadata = _save_processed_dataset(
        result_df,
        request.dataset_id,
        operation,
        "dataset.csv",
    )

    return _result(
        metadata=metadata,
        source_dataset_id=request.dataset_id,
        operation=operation,
        df=result_df,
        message=message,
    )

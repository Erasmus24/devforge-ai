
import json
import logging
import uuid

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd


logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PREVIEW_ROWS = 100

DATASET_STORAGE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "model_studio"
    / "datasets"
)


class DatasetError(Exception):
    """Raised when a dataset operation fails."""


def ensure_storage_directory() -> None:
    DATASET_STORAGE.mkdir(parents=True, exist_ok=True)


def _dataset_directory(dataset_id: str) -> Path:
    try:
        uuid.UUID(dataset_id)
    except ValueError as exc:
        raise DatasetError("Invalid dataset ID.") from exc

    return DATASET_STORAGE / dataset_id


def _metadata_path(dataset_id: str) -> Path:
    return _dataset_directory(dataset_id) / "metadata.json"


def _csv_path(dataset_id: str) -> Path:
    return _dataset_directory(dataset_id) / "dataset.csv"


def _read_metadata(dataset_id: str) -> dict[str, Any]:
    path = _metadata_path(dataset_id)

    if not path.exists():
        raise DatasetError("Dataset not found.")

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Could not read dataset metadata.")
        raise DatasetError("Dataset metadata could not be read.") from exc


def _read_dataframe(dataset_id: str) -> pd.DataFrame:
    path = _csv_path(dataset_id)

    if not path.exists():
        raise DatasetError("Dataset file not found.")

    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.exception("Could not read dataset CSV.")
        raise DatasetError("Dataset could not be processed.") from exc


def _profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    columns = []

    for column in df.columns:
        series = df[column]
        missing = int(series.isna().sum())

        column_info = {
            "name": str(column),
            "data_type": str(series.dtype),
            "total_values": int(len(series)),
            "non_null_values": int(series.notna().sum()),
            "missing_values": missing,
            "missing_percentage": round(
                (missing / len(df)) * 100, 2
            ) if len(df) else 0,
            "unique_values": int(series.nunique()),
            "sample_values": [
                str(value)
                for value in series.dropna().head(5).tolist()
            ],
        }

        if pd.api.types.is_numeric_dtype(series):
            column_info["statistics"] = {
                "mean": _safe_number(series.mean()),
                "median": _safe_number(series.median()),
                "minimum": _safe_number(series.min()),
                "maximum": _safe_number(series.max()),
                "standard_deviation": _safe_number(series.std()),
            }

        columns.append(column_info)

    duplicate_rows = int(df.duplicated().sum())

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": duplicate_rows,
        "memory_usage_bytes": int(
            df.memory_usage(deep=True).sum()
        ),
        "columns": columns,
    }


def _safe_number(value: Any) -> float | None:
    if pd.isna(value):
        return None

    return float(value)


def upload_dataset(
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    ensure_storage_directory()

    if not filename.lower().endswith(".csv"):
        raise DatasetError("Only CSV files are supported.")

    if not content:
        raise DatasetError("The uploaded file is empty.")

    if len(content) > MAX_UPLOAD_SIZE:
        raise DatasetError("File exceeds the 10 MB upload limit.")

    try:
        df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        logger.exception("CSV upload could not be parsed.")
        raise DatasetError(
            "Invalid CSV file or unsupported CSV format."
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetError("The CSV dataset contains no usable data.")

    if len(df.columns) > 200:
        raise DatasetError("The dataset exceeds the 200-column limit.")

    if df.columns.duplicated().any():
        raise DatasetError(
            "The CSV contains duplicate column names."
        )

    dataset_id = str(uuid.uuid4())
    dataset_directory = _dataset_directory(dataset_id)
    dataset_directory.mkdir(parents=True, exist_ok=False)

    safe_filename = Path(filename).name

    try:
        df.to_csv(
            dataset_directory / "dataset.csv",
            index=False,
        )

        metadata = {
            "dataset_id": dataset_id,
            "filename": safe_filename,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "file_size_bytes": len(content),
            "profile": _profile_dataframe(df),
        }

        (dataset_directory / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        return metadata

    except Exception as exc:
        import shutil

        shutil.rmtree(dataset_directory, ignore_errors=True)

        logger.exception("Dataset could not be stored.")
        raise DatasetError("Dataset could not be saved.") from exc


def get_dataset(dataset_id: str) -> dict[str, Any]:
    metadata = _read_metadata(dataset_id)

    return {
        **metadata,
        "preview": get_dataset_preview(dataset_id),
    }


def get_dataset_preview(
    dataset_id: str,
    limit: int = 20,
) -> dict[str, Any]:
    if limit < 1 or limit > MAX_PREVIEW_ROWS:
        raise DatasetError(
            f"Preview limit must be between 1 and {MAX_PREVIEW_ROWS}."
        )

    df = _read_dataframe(dataset_id)

    preview_df = df.head(limit).astype(object).where(
        pd.notna(df.head(limit)),
        None,
    )

    return {
        "columns": [str(column) for column in df.columns],
        "rows": preview_df.to_dict(orient="records"),
        "returned_rows": len(preview_df),
        "total_rows": len(df),
    }


def list_datasets() -> list[dict[str, Any]]:
    ensure_storage_directory()

    datasets = []

    for directory in DATASET_STORAGE.iterdir():
        if not directory.is_dir():
            continue

        metadata_file = directory / "metadata.json"

        if not metadata_file.exists():
            continue

        try:
            datasets.append(
                json.loads(metadata_file.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError):
            logger.warning(
                "Skipping unreadable dataset metadata: %s",
                directory.name,
            )

    return sorted(
        datasets,
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )


def delete_dataset(dataset_id: str) -> dict[str, str]:
    import shutil

    directory = _dataset_directory(dataset_id)

    if not directory.exists():
        raise DatasetError("Dataset not found.")

    shutil.rmtree(directory)

    return {
        "dataset_id": dataset_id,
        "message": "Dataset deleted successfully.",
    }

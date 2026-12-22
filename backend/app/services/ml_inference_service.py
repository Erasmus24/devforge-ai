from math import isfinite
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from app.services import ml_deployment_runtime as runtime
from app.services import ml_deployment_service as deployments
from app.services import ml_prediction_history_service as history


def _validate_records(records: list[dict[str, Any]]) -> None:
    """Validate prediction records before constructing a DataFrame."""
    if not isinstance(records, list) or not records:
        raise ValueError("At least one prediction record is required.")

    if len(records) > 1000:
        raise ValueError("A maximum of 1000 prediction records is allowed.")

    expected_columns = None

    for index, record in enumerate(records):
        if not isinstance(record, dict) or not record:
            raise ValueError(
                f"Prediction record {index} must be a non-empty object."
            )

        columns = set(record.keys())

        if not all(
            isinstance(column, str) and column.strip()
            for column in columns
        ):
            raise ValueError("Feature names must be non-empty strings.")

        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise ValueError(
                "All prediction records must contain identical features."
            )

        for feature, value in record.items():
            if isinstance(value, (dict, list, tuple, set)):
                raise ValueError(
                    f"Feature '{feature}' must contain a scalar value."
                )

            if isinstance(value, (int, float, np.number)):
                if not isfinite(value):
                    raise ValueError(
                        f"Feature '{feature}' must contain a finite number."
                    )


def _to_json_safe(value: Any) -> Any:
    """Convert NumPy and pandas prediction values into JSON-safe values."""
    if hasattr(value, "tolist"):
        return _to_json_safe(value.tolist())

    if hasattr(value, "item"):
        return _to_json_safe(value.item())

    if isinstance(value, dict):
        return {
            str(key): _to_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]

    if isinstance(value, float) and not isfinite(value):
        return None

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise ValueError(
        f"Unsupported prediction output type: {type(value).__name__}"
    )


def predict(
    deployment_id: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate predictions and persist their execution history."""
    deployment = deployments.get_deployment(deployment_id)

    history_record = history.create_prediction_record(
        deployment_id=deployment_id,
        model_name=deployment["model_name"] if deployment else None,
        model_version=(
            str(deployment["model_version"])
            if deployment else None
        ),
        input_records=records,
    )

    prediction_id = history_record["prediction_id"]

    try:
        if deployment is None:
            raise ValueError("Deployment not found.")

        if deployment["status"] != "ACTIVE":
            raise ValueError("Deployment is not active.")

        _validate_records(records)

        model = runtime.get_loaded_model(deployment_id)
        input_frame = pd.DataFrame(records)

        started_at = perf_counter()
        predictions = model.predict(input_frame)
        execution_time_ms = (perf_counter() - started_at) * 1000

        safe_predictions = _to_json_safe(predictions)
        execution_time_ms = round(execution_time_ms, 3)

        history.update_prediction_record(
            prediction_id,
            status="SUCCEEDED",
            predictions=safe_predictions,
            execution_time_ms=execution_time_ms,
        )

        return {
            "prediction_id": prediction_id,
            "deployment_id": deployment_id,
            "model_name": deployment["model_name"],
            "model_version": str(deployment["model_version"]),
            "prediction_count": len(records),
            "predictions": safe_predictions,
            "execution_time_ms": execution_time_ms,
        }

    except Exception as exc:
        try:
            history.update_prediction_record(
                prediction_id,
                status="FAILED",
                error_message=str(exc)[:5000],
            )
        except Exception:
            # Preserve the original inference exception.
            pass

        raise

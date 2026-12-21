import json
from collections import Counter
from math import isfinite
from statistics import mean, pstdev
from datetime import datetime, timezone
from typing import Any

from app.services import ml_deployment_service as deployments


def _is_numeric(value: Any) -> bool:
    """Return whether a value is a finite numeric scalar."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _summarize_values(values: list[Any]) -> dict[str, Any]:
    """Calculate numeric or categorical statistics for scalar values."""
    present_values = [
        value for value in values
        if value is not None
    ]

    numeric_values = [
        float(value) for value in present_values
        if _is_numeric(value)
    ]

    categories = Counter(
        str(value) for value in present_values
        if not _is_numeric(value)
    )

    result = {
        "observed_count": len(present_values),
        "missing_count": len(values) - len(present_values),
        "numeric_count": len(numeric_values),
        "categorical_count": sum(categories.values()),
        "categories": dict(
            sorted(
                categories.items(),
                key=lambda item: (-item[1], item[0]),
            )[:20]
        ),
        "mean": None,
        "standard_deviation": None,
        "minimum": None,
        "maximum": None,
    }

    if numeric_values:
        result.update({
            "mean": round(mean(numeric_values), 6),
            "standard_deviation": round(
                pstdev(numeric_values),
                6,
            ),
            "minimum": round(min(numeric_values), 6),
            "maximum": round(max(numeric_values), 6),
        })

    return result


def _summarize_inputs(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate feature-level input statistics."""
    feature_names = sorted({
        feature
        for record in records
        for feature in record
    })

    features = {}

    for feature in feature_names:
        values = [
            record.get(feature)
            for record in records
        ]

        features[feature] = _summarize_values(values)

    return {
        "record_count": len(records),
        "feature_count": len(feature_names),
        "features": features,
    }


def _summarize_predictions(
    predictions: list[Any],
) -> dict[str, Any]:
    """Calculate output distributions and numeric statistics."""
    values = [
        value
        for prediction in predictions
        for value in (
            prediction
            if isinstance(prediction, list)
            else [prediction]
        )
    ]

    summary = _summarize_values(values)

    categories = Counter(
        str(value) for value in values
        if value is not None and not _is_numeric(value)
    )

    return {
        "prediction_count": len(values),
        "numeric_prediction_count": summary["numeric_count"],
        "categorical_prediction_count": summary["categorical_count"],
        "missing_prediction_count": summary["missing_count"],
        "mean": summary["mean"],
        "standard_deviation": summary["standard_deviation"],
        "minimum": summary["minimum"],
        "maximum": summary["maximum"],
        "class_distribution": dict(
            sorted(
                categories.items(),
                key=lambda item: (-item[1], item[0]),
            )[:50]
        ),
    }


def _normalize_timestamp(
    value: str | None,
    field_name: str,
) -> str | None:
    """Validate and normalize an ISO 8601 timestamp to UTC."""
    if value is None:
        return None

    try:
        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a valid ISO 8601 timestamp."
        ) from exc

    if parsed.tzinfo is None:
        raise ValueError(
            f"{field_name} must include a timezone."
        )

    return parsed.astimezone(timezone.utc).isoformat()


def get_model_performance_metrics(
    *,
    deployment_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> dict[str, Any]:
    """Aggregate input and output characteristics of successful predictions."""
    normalized_start = _normalize_timestamp(
        start_time,
        "start_time",
    )
    normalized_end = _normalize_timestamp(
        end_time,
        "end_time",
    )

    if (
        normalized_start is not None
        and normalized_end is not None
        and normalized_start > normalized_end
    ):
        raise ValueError(
            "start_time cannot be later than end_time."
        )

    if deployment_id is not None and not deployment_id.strip():
        raise ValueError("Deployment ID cannot be empty.")

    conditions = ["status = 'SUCCEEDED'"]
    parameters: list[Any] = []

    if deployment_id is not None:
        conditions.append("deployment_id = ?")
        parameters.append(deployment_id)

    if normalized_start is not None:
        conditions.append("created_at >= ?")
        parameters.append(normalized_start)

    if normalized_end is not None:
        conditions.append("created_at <= ?")
        parameters.append(normalized_end)

    where_clause = " AND ".join(conditions)

    connection = deployments.get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT
                deployment_id,
                model_name,
                model_version,
                input_records,
                predictions
            FROM model_prediction_history
            WHERE {where_clause}
            ORDER BY created_at ASC, prediction_id ASC
            """,
            parameters,
        ).fetchall()

        input_records = []
        prediction_values = []
        deployment_groups = {}

        for row in rows:
            records = json.loads(row["input_records"])
            predictions = json.loads(row["predictions"])

            input_records.extend(records)
            prediction_values.extend(
                predictions
                if isinstance(predictions, list)
                else [predictions]
            )

            key = (
                row["deployment_id"],
                row["model_name"],
                row["model_version"],
            )

            group = deployment_groups.setdefault(
                key,
                {
                    "input_records": [],
                    "predictions": [],
                },
            )

            group["input_records"].extend(records)
            group["predictions"].extend(
                predictions
                if isinstance(predictions, list)
                else [predictions]
            )

        deployments_result = [
            {
                "deployment_id": key[0],
                "model_name": key[1],
                "model_version": key[2],
                "input_statistics": _summarize_inputs(
                    group["input_records"]
                ),
                "output_statistics": _summarize_predictions(
                    group["predictions"]
                ),
            }
            for key, group in sorted(
                deployment_groups.items(),
                key=lambda item: item[0][0],
            )
        ]

        return {
            "filters": {
                "deployment_id": deployment_id,
                "start_time": normalized_start,
                "end_time": normalized_end,
            },
            "successful_request_count": len(rows),
            "input_statistics": _summarize_inputs(input_records),
            "output_statistics": _summarize_predictions(
                prediction_values
            ),
            "deployments": deployments_result,
        }
    finally:
        connection.close()

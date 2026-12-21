from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np

from app.services import (
    ml_deployment_service as deployments,
    mlflow_tracking_service as tracking,
)


logger = logging.getLogger(__name__)

MODEL_STORAGE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "model_studio"
    / "models"
)

PSI_EPSILON = 1e-6
MIN_DRIFT_OBSERVATIONS = 30


def _normalize_timestamp(value: str | None) -> str | None:
    """Validate an ISO 8601 timestamp and normalize it to UTC."""
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError("Timestamp must be a valid ISO 8601 string.")

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            "Timestamp must be a valid ISO 8601 string."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone.")

    return parsed.astimezone(timezone.utc).isoformat()


def _validate_time_range(
    start_time: str | None,
    end_time: str | None,
) -> tuple[str | None, str | None]:
    start = _normalize_timestamp(start_time)
    end = _normalize_timestamp(end_time)

    if start is not None and end is not None:
        if datetime.fromisoformat(start) > datetime.fromisoformat(end):
            raise ValueError("Start time cannot be later than end time.")

    return start, end


def _calculate_psi(
    expected: list[float],
    actual: list[float],
) -> float:
    """Calculate Population Stability Index with smoothing."""
    if len(expected) != len(actual) or not expected:
        raise ValueError("PSI distributions must have matching bins.")

    expected_values = np.asarray(expected, dtype=float)
    actual_values = np.asarray(actual, dtype=float)

    if (
        not np.all(np.isfinite(expected_values))
        or not np.all(np.isfinite(actual_values))
        or np.any(expected_values < 0)
        or np.any(actual_values < 0)
    ):
        raise ValueError("PSI distributions must contain finite, non-negative values.")

    if expected_values.sum() <= 0 or actual_values.sum() <= 0:
        raise ValueError("PSI distributions must have positive totals.")

    expected_values = expected_values / expected_values.sum()
    actual_values = actual_values / actual_values.sum()

    expected_values = np.clip(
        expected_values,
        PSI_EPSILON,
        None,
    )
    actual_values = np.clip(
        actual_values,
        PSI_EPSILON,
        None,
    )

    expected_values /= expected_values.sum()
    actual_values /= actual_values.sum()

    return float(
        np.sum(
            (actual_values - expected_values)
            * np.log(actual_values / expected_values)
        )
    )




def _compare_numeric_feature(
    baseline: dict[str, Any],
    production_values: list[Any],
) -> dict[str, Any]:
    """Compare production numeric values against a training histogram."""

    numeric_values: list[float] = []
    missing_count = 0
    invalid_count = 0

    for value in production_values:
        if value is None:
            missing_count += 1
            continue

        if isinstance(value, bool):
            invalid_count += 1
            continue

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            invalid_count += 1
            continue

        if not np.isfinite(numeric_value):
            invalid_count += 1
            continue

        numeric_values.append(numeric_value)

    sample_count = len(production_values)
    observed_count = len(numeric_values)

    baseline_missing_rate = float(
        baseline.get("missing_rate", 0.0)
    )
    baseline_invalid_rate = float(
        baseline.get("invalid_numeric_rate", 0.0)
    )

    if not 0.0 <= baseline_missing_rate <= 1.0:
        raise ValueError("Numeric baseline missing rate is invalid.")

    if not 0.0 <= baseline_invalid_rate <= 1.0:
        raise ValueError("Numeric baseline invalid rate is invalid.")

    production_missing_rate = (
        missing_count / sample_count if sample_count else 0.0
    )
    production_invalid_rate = (
        invalid_count / sample_count if sample_count else 0.0
    )

    missing_rate_delta = abs(
        production_missing_rate - baseline_missing_rate
    )
    invalid_rate_delta = abs(
        production_invalid_rate - baseline_invalid_rate
    )

    edges = baseline.get("bin_edges", [])
    baseline_counts = baseline.get("bin_counts", [])

    if not edges and not baseline_counts:
        return {
            "sample_count": sample_count,
            "observed_count": observed_count,
            "missing_count": missing_count,
            "invalid_count": invalid_count,
            "psi": None,
            "drift_score": max(
                missing_rate_delta,
                invalid_rate_delta,
            ),
            "drift_level": (
                _classify_drift(max(missing_rate_delta, invalid_rate_delta))
                if sample_count
                else "INSUFFICIENT_DATA"
            ),
            "baseline_missing_rate": baseline_missing_rate,
            "production_missing_rate": production_missing_rate,
            "missing_rate_delta": missing_rate_delta,
            "baseline_invalid_rate": baseline_invalid_rate,
            "production_invalid_rate": production_invalid_rate,
            "invalid_rate_delta": invalid_rate_delta,
            "production_statistics": None,
        }

    if len(edges) < 2 or len(baseline_counts) != len(edges) - 1:
        raise ValueError("Numeric baseline histogram is invalid.")

    baseline_counts = np.asarray(baseline_counts, dtype=float)

    if (
        not np.all(np.isfinite(baseline_counts))
        or np.any(baseline_counts < 0)
        or baseline_counts.sum() <= 0
    ):
        raise ValueError("Numeric baseline histogram counts are invalid.")

    if observed_count == 0:
        return {
            "sample_count": sample_count,
            "observed_count": 0,
            "missing_count": missing_count,
            "invalid_count": invalid_count,
            "psi": None,
            "drift_score": max(
                missing_rate_delta,
                invalid_rate_delta,
            ),
            "drift_level": (
                _classify_drift(max(missing_rate_delta, invalid_rate_delta))
                if sample_count
                else "INSUFFICIENT_DATA"
            ),
            "baseline_missing_rate": baseline_missing_rate,
            "production_missing_rate": production_missing_rate,
            "missing_rate_delta": missing_rate_delta,
            "baseline_invalid_rate": baseline_invalid_rate,
            "production_invalid_rate": production_invalid_rate,
            "invalid_rate_delta": invalid_rate_delta,
            "production_statistics": None,
        }

    edges_array = np.asarray(edges, dtype=float)

    if (
        not np.all(np.isfinite(edges_array))
        or np.any(np.diff(edges_array) <= 0)
    ):
        raise ValueError("Numeric baseline histogram edges are invalid.")

    values_array = np.asarray(numeric_values, dtype=float)

    histogram_counts, _ = np.histogram(
        values_array,
        bins=edges_array,
    )

    underflow_count = int(np.sum(values_array < edges_array[0]))
    overflow_count = int(np.sum(values_array > edges_array[-1]))

    actual_counts = [
        underflow_count,
        *histogram_counts.astype(int).tolist(),
        overflow_count,
    ]

    expected_counts = [
        0.0,
        *baseline_counts.tolist(),
        0.0,
    ]

    psi = _calculate_psi(
        expected_counts,
        actual_counts,
    )

    drift_score = max(
        psi,
        missing_rate_delta,
        invalid_rate_delta,
    )

    return {
        "sample_count": sample_count,
        "observed_count": observed_count,
        "missing_count": missing_count,
        "invalid_count": invalid_count,
        "psi": psi,
        "drift_score": drift_score,
        "drift_level": _classify_drift(drift_score),
        "baseline_missing_rate": baseline_missing_rate,
        "production_missing_rate": production_missing_rate,
        "missing_rate_delta": missing_rate_delta,
        "baseline_invalid_rate": baseline_invalid_rate,
        "production_invalid_rate": production_invalid_rate,
        "invalid_rate_delta": invalid_rate_delta,
        "production_statistics": {
            "minimum": float(np.min(values_array)),
            "maximum": float(np.max(values_array)),
            "mean": float(np.mean(values_array)),
            "standard_deviation": float(np.std(values_array)),
        },
        "production_distribution": {
            "underflow_count": underflow_count,
            "bin_counts": histogram_counts.astype(int).tolist(),
            "overflow_count": overflow_count,
        },
    }


def _compare_categorical_feature(
    baseline: dict[str, Any],
    production_values: list[Any],
) -> dict[str, Any]:
    """Compare production category frequencies against training data."""

    baseline_counts = baseline.get("category_counts", {})
    other_count = baseline.get("other_count", 0)

    if not isinstance(baseline_counts, dict):
        raise ValueError("Categorical baseline counts are invalid.")

    if (
        isinstance(other_count, bool)
        or not isinstance(other_count, (int, float))
        or not np.isfinite(other_count)
        or other_count < 0
    ):
        raise ValueError("Categorical baseline other_count is invalid.")

    expected_categories = {}

    for category, count in baseline_counts.items():
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float))
            or not np.isfinite(count)
            or count < 0
        ):
            raise ValueError("Categorical baseline contains invalid counts.")

        expected_categories[str(category)] = float(count)

    expected_total = (
        sum(expected_categories.values()) + float(other_count)
    )

    sample_count = len(production_values)
    missing_count = 0
    production_counts = {
        category: 0 for category in expected_categories
    }
    production_other_count = 0

    for value in production_values:
        if value is None:
            missing_count += 1
            continue

        if isinstance(value, float) and not np.isfinite(value):
            missing_count += 1
            continue

        category = str(value)

        if category in production_counts:
            production_counts[category] += 1
        else:
            production_other_count += 1

    observed_count = sample_count - missing_count

    baseline_missing_rate = float(
        baseline.get("missing_rate", 0.0)
    )

    if not np.isfinite(baseline_missing_rate) or not (
        0.0 <= baseline_missing_rate <= 1.0
    ):
        raise ValueError("Categorical baseline missing rate is invalid.")

    production_missing_rate = (
        missing_count / sample_count if sample_count else 0.0
    )

    missing_rate_delta = abs(
        production_missing_rate - baseline_missing_rate
    )

    result = {
        "sample_count": sample_count,
        "observed_count": observed_count,
        "missing_count": missing_count,
        "invalid_count": 0,
        "baseline_missing_rate": baseline_missing_rate,
        "production_missing_rate": production_missing_rate,
        "missing_rate_delta": missing_rate_delta,
        "production_distribution": {
            **production_counts,
            "__other__": production_other_count,
        },
    }

    if observed_count == 0 or expected_total <= 0:
        return {
            **result,
            "psi": None,
            "drift_score": missing_rate_delta,
            "drift_level": (
                _classify_drift(missing_rate_delta)
                if sample_count
                else "INSUFFICIENT_DATA"
            ),
        }

    expected_distribution = [
        *expected_categories.values(),
        float(other_count),
    ]

    actual_distribution = [
        *production_counts.values(),
        production_other_count,
    ]

    psi = _calculate_psi(
        expected_distribution,
        actual_distribution,
    )

    drift_score = max(psi, missing_rate_delta)

    return {
        **result,
        "psi": psi,
        "drift_score": drift_score,
        "drift_level": _classify_drift(drift_score),
    }


def _load_drift_baseline(deployment_id: str) -> dict[str, Any]:
    """Resolve and load the training baseline for a deployment."""

    deployment = deployments.get_deployment(deployment_id)

    if deployment is None:
        raise ValueError("Deployment not found.")

    model_name = deployment.get("model_name")
    model_version = deployment.get("model_version")

    if not model_name or not model_version:
        raise ValueError("Deployment model information is incomplete.")

    version_details = tracking.get_model_version_details(
        model_name,
        model_version,
    )

    run_id = version_details.get("run_id")

    if not run_id:
        raise ValueError("Deployment MLflow run information is unavailable.")

    run_details = tracking.get_training_run_details(run_id)
    model_id = run_details.get("tags", {}).get("model_id")

    if not model_id:
        raise ValueError("Training run does not contain a model ID.")

    try:
        validated_model_id = str(UUID(model_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Training run contains an invalid model ID.") from exc

    baseline_path = MODEL_STORAGE / validated_model_id / "drift_baseline.json"

    if not baseline_path.is_file():
        raise ValueError(
            "Drift baseline is unavailable for this model. "
            "Models trained before drift baseline support must be retrained."
        )

    try:
        with baseline_path.open("r", encoding="utf-8") as file:
            baseline = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Unable to read drift baseline.")
        raise ValueError("Training drift baseline could not be read.") from exc

    if (
        not isinstance(baseline, dict)
        or baseline.get("schema_version") != 1
        or not isinstance(baseline.get("features"), dict)
        or baseline.get("model_id") != validated_model_id
    ):
        raise ValueError("Training drift baseline has an invalid structure.")

    return baseline


def _load_production_records(
    deployment_id: str,
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 10000,
) -> tuple[list[dict[str, Any]], int]:
    """Load production observations and count selected prediction requests."""

    if not isinstance(deployment_id, str) or not deployment_id.strip():
        raise ValueError("Deployment ID must be a non-empty string.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > 10000
    ):
        raise ValueError("Limit must be between 1 and 10000.")

    start, end = _validate_time_range(start_time, end_time)

    conditions = [
        "deployment_id = ?",
        "status IN ('SUCCEEDED', 'FAILED')",
    ]
    parameters: list[Any] = [deployment_id]

    if start is not None:
        conditions.append("created_at >= ?")
        parameters.append(start)

    if end is not None:
        conditions.append("created_at <= ?")
        parameters.append(end)

    parameters.append(limit)

    connection = deployments.get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT prediction_id, input_records, status, created_at
            FROM model_prediction_history
            WHERE {" AND ".join(conditions)}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            parameters,
        ).fetchall()
    finally:
        connection.close()

    records: list[dict[str, Any]] = []

    for row in rows:
        try:
            input_records = json.loads(row["input_records"])
        except (TypeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Skipping prediction %s with invalid input JSON.",
                row["prediction_id"],
            )
            continue

        if not isinstance(input_records, list):
            logger.warning(
                "Skipping prediction %s with invalid input structure.",
                row["prediction_id"],
            )
            continue

        for record in input_records:
            if isinstance(record, dict):
                records.append(record)

    return records, len(rows)



def detect_data_drift(
    deployment_id: str,
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 10000,
) -> dict[str, Any]:
    """Compare production input distributions with the training baseline."""

    if not isinstance(deployment_id, str) or not deployment_id.strip():
        raise ValueError("Deployment ID must be a non-empty string.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > 10000
    ):
        raise ValueError("Limit must be between 1 and 10000.")

    start, end = _validate_time_range(start_time, end_time)

    baseline = _load_drift_baseline(deployment_id)

    production_records, prediction_request_count = _load_production_records(
        deployment_id,
        start_time=start,
        end_time=end,
        limit=limit,
    )

    deployment = deployments.get_deployment(deployment_id)

    feature_baselines = baseline["features"]
    feature_results: dict[str, dict[str, Any]] = {}

    baseline_feature_names = set(feature_baselines)

    production_feature_names = {
        str(feature)
        for record in production_records
        for feature in record
    }

    for feature_name, feature_baseline in feature_baselines.items():
        production_values = [
            record.get(feature_name)
            for record in production_records
        ]

        feature_type = feature_baseline.get("feature_type")

        if feature_type == "numeric":
            result = _compare_numeric_feature(
                feature_baseline,
                production_values,
            )
        elif feature_type == "categorical":
            result = _compare_categorical_feature(
                feature_baseline,
                production_values,
            )
        else:
            raise ValueError(
                f"Unsupported baseline feature type: {feature_type}"
            )

        result["feature_type"] = feature_type

        feature_results[feature_name] = result

    unseen_features = sorted(
        production_feature_names - baseline_feature_names
    )

    for feature_name in unseen_features:
        feature_results[feature_name] = {
            "feature_type": "unseen",
            "sample_count": len(production_records),
            "observed_count": sum(
                feature_name in record
                and record[feature_name] is not None
                for record in production_records
            ),
            "missing_count": sum(
                feature_name not in record
                or record[feature_name] is None
                for record in production_records
            ),
            "invalid_count": 0,
            "psi": None,
            "drift_score": None,
            "drift_level": "SIGNIFICANT",
            "status": "UNSEEN_FEATURE",
        }

    production_feature_results = list(feature_results.values())
    observation_count = len(production_records)

    sample_confidence = {
        "observation_count": observation_count,
        "minimum_observations": MIN_DRIFT_OBSERVATIONS,
        "status": (
            "SUFFICIENT_SAMPLE"
            if observation_count >= MIN_DRIFT_OBSERVATIONS
            else "INSUFFICIENT_SAMPLE"
        ),
    }

    if not production_records:
        overall_status = "NO_PRODUCTION_DATA"
    elif unseen_features:
        overall_status = "SIGNIFICANT"
    elif any(
        result["drift_level"] == "SIGNIFICANT"
        for result in production_feature_results
    ):
        overall_status = "SIGNIFICANT"
    elif any(
        result["drift_level"] == "MODERATE"
        for result in production_feature_results
    ):
        overall_status = "MODERATE"
    elif any(
        result["drift_level"] == "LOW"
        for result in production_feature_results
    ):
        overall_status = "LOW"
    else:
        overall_status = "INSUFFICIENT_DATA"

    return {
        "deployment_id": deployment_id,
        "deployment_name": deployment.get("deployment_name"),
        "model_name": deployment.get("model_name"),
        "model_version": deployment.get("model_version"),
        "baseline": {
            "schema_version": baseline["schema_version"],
            "model_id": baseline["model_id"],
            "created_at": baseline.get("created_at"),
            "training_rows": baseline.get("training_rows"),
            "feature_count": len(feature_baselines),
        },
        "production_data": {
            "prediction_request_count": prediction_request_count,
            "observation_count": observation_count,
            "feature_count": len(feature_results),
            "unseen_feature_count": len(unseen_features),
            "request_limit": limit,
        },
        "sample_confidence": sample_confidence,
        "overall_drift_level": overall_status,
        "features": feature_results,
        "unseen_features": unseen_features,
        "filters": {
            "start_time": start,
            "end_time": end,
        },
    }

def _classify_drift(score: float) -> str:
    """Classify PSI using conventional initial thresholds."""
    if score >= 0.25:
        return "SIGNIFICANT"

    if score >= 0.10:
        return "MODERATE"

    return "LOW"

from datetime import datetime, timezone
from typing import Any

from app.services import ml_deployment_service as deployments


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


def _calculate_metrics(row: Any) -> dict[str, Any]:
    """Convert an aggregate database row into monitoring metrics."""
    total = row["total_requests"] or 0
    succeeded = row["succeeded"] or 0
    failed = row["failed"] or 0
    pending = row["pending"] or 0
    completed = succeeded + failed

    success_rate = (
        (succeeded / completed) * 100
        if completed else 0.0
    )

    failure_rate = (
        (failed / completed) * 100
        if completed else 0.0
    )

    def latency_value(column: str) -> float | None:
        value = row[column]
        return round(value, 3) if value is not None else None

    return {
        "total_requests": total,
        "completed_requests": completed,
        "successful_requests": succeeded,
        "failed_requests": failed,
        "pending_requests": pending,
        "success_rate_percent": round(success_rate, 2),
        "failure_rate_percent": round(failure_rate, 2),
        "prediction_volume": row["prediction_volume"] or 0,
        "latency_sample_count": row["latency_sample_count"] or 0,
        "average_latency_ms": latency_value("average_latency_ms"),
        "minimum_latency_ms": latency_value("minimum_latency_ms"),
        "maximum_latency_ms": latency_value("maximum_latency_ms"),
    }


def get_prediction_metrics(
    *,
    deployment_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> dict[str, Any]:
    """Aggregate prediction metrics globally or for one deployment."""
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

    conditions = []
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

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    aggregate_query = f"""
        SELECT
            COUNT(*) AS total_requests,
            SUM(CASE WHEN status = 'SUCCEEDED' THEN 1 ELSE 0 END)
                AS succeeded,
            SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END)
                AS failed,
            SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END)
                AS pending,
            SUM(prediction_count) AS prediction_volume,
            COUNT(execution_time_ms) AS latency_sample_count,
            AVG(execution_time_ms) AS average_latency_ms,
            MIN(execution_time_ms) AS minimum_latency_ms,
            MAX(execution_time_ms) AS maximum_latency_ms
        FROM model_prediction_history
        {where_clause}
    """

    deployment_query = f"""
        SELECT
            deployment_id,
            model_name,
            model_version,
            COUNT(*) AS total_requests,
            SUM(CASE WHEN status = 'SUCCEEDED' THEN 1 ELSE 0 END)
                AS succeeded,
            SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END)
                AS failed,
            SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END)
                AS pending,
            SUM(prediction_count) AS prediction_volume,
            COUNT(execution_time_ms) AS latency_sample_count,
            AVG(execution_time_ms) AS average_latency_ms,
            MIN(execution_time_ms) AS minimum_latency_ms,
            MAX(execution_time_ms) AS maximum_latency_ms
        FROM model_prediction_history
        {where_clause}
        GROUP BY deployment_id, model_name, model_version
        ORDER BY total_requests DESC, deployment_id ASC
    """

    connection = deployments.get_database_connection()

    try:
        aggregate_row = connection.execute(
            aggregate_query,
            parameters,
        ).fetchone()

        deployment_rows = connection.execute(
            deployment_query,
            parameters,
        ).fetchall()

        return {
            "filters": {
                "deployment_id": deployment_id,
                "start_time": normalized_start,
                "end_time": normalized_end,
            },
            "metrics": _calculate_metrics(aggregate_row),
            "deployments": [
                {
                    "deployment_id": row["deployment_id"],
                    "model_name": row["model_name"],
                    "model_version": row["model_version"],
                    **_calculate_metrics(row),
                }
                for row in deployment_rows
            ],
        }
    finally:
        connection.close()

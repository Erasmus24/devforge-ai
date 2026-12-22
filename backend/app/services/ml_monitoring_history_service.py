import json
import logging
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

from app.services import ml_deployment_service as deployments


logger = logging.getLogger(__name__)


def initialize_monitoring_history_database() -> None:
    """Create persistent storage for model monitoring snapshots."""
    connection = deployments.get_database_connection()

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS model_monitoring_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                deployment_id TEXT NOT NULL,
                health_status TEXT NOT NULL,
                evaluated_at TEXT NOT NULL,
                snapshot_data TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_monitoring_snapshots_deployment
            ON model_monitoring_snapshots (deployment_id, evaluated_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_monitoring_snapshots_evaluated_at
            ON model_monitoring_snapshots (evaluated_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_monitoring_snapshots_health_status
            ON model_monitoring_snapshots (health_status)
            """
        )

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _deserialize_snapshot(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None

    result = dict(row)
    try:
        snapshot_data = json.loads(result["snapshot_data"])
    except (TypeError, json.JSONDecodeError) as exc:
        logger.warning(
            "Ignoring malformed monitoring snapshot JSON for snapshot %s.",
            result.get("snapshot_id"),
            exc_info=exc,
        )
        return None

    if not isinstance(snapshot_data, dict):
        logger.warning(
            "Ignoring monitoring snapshot with non-object JSON data: %s.",
            result.get("snapshot_id"),
        )
        return None

    result["snapshot_data"] = snapshot_data
    return result


def create_monitoring_snapshot(
    health_result: dict,
) -> dict:
    """Persist a complete model health evaluation."""
    if not isinstance(health_result, dict):
        raise ValueError("Health result must be a dictionary.")

    deployment = health_result.get("deployment")
    if not isinstance(deployment, dict):
        raise ValueError("Health result must contain deployment details.")

    deployment_id = deployment.get("deployment_id")
    if not isinstance(deployment_id, str) or not deployment_id.strip():
        raise ValueError("Health result must contain a deployment ID.")

    health_status = health_result.get("health_status")
    if not isinstance(health_status, str) or not health_status.strip():
        raise ValueError("Health result must contain a health status.")

    evaluated_at = health_result.get("evaluated_at")
    if not isinstance(evaluated_at, str) or not evaluated_at.strip():
        raise ValueError("Health result must contain an evaluation timestamp.")

    try:
        snapshot_json = json.dumps(
            health_result,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Health result must contain valid JSON-compatible data."
        ) from exc

    snapshot_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    connection = deployments.get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO model_monitoring_snapshots (
                snapshot_id,
                deployment_id,
                health_status,
                evaluated_at,
                snapshot_data,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot_id,
                deployment_id,
                health_status,
                evaluated_at,
                snapshot_json,
                created_at,
            ),
        )

        connection.commit()

        row = connection.execute(
            """
            SELECT *
            FROM model_monitoring_snapshots
            WHERE snapshot_id = ?
            """,
            (snapshot_id,),
        ).fetchone()

        return _deserialize_snapshot(row)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_monitoring_snapshot(
    snapshot_id: str,
) -> dict | None:
    """Retrieve a persisted monitoring snapshot by ID."""
    connection = deployments.get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM model_monitoring_snapshots
            WHERE snapshot_id = ?
            """,
            (snapshot_id,),
        ).fetchone()

        return _deserialize_snapshot(row)
    finally:
        connection.close()


def list_monitoring_snapshots(
    deployment_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
    start_time: str | None = None,
    end_time: str | None = None,
) -> list[dict]:
    """Retrieve monitoring snapshots with optional filters and pagination."""
    if limit < 1:
        raise ValueError("Limit must be greater than zero.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    def normalize_timestamp(value: str | None, field_name: str) -> str | None:
        if value is None:
            return None

        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO 8601 timestamp."
            ) from exc

        if parsed.tzinfo is None:
            raise ValueError(
                f"{field_name} must include a timezone."
            )

        return parsed.astimezone(timezone.utc).isoformat()

    normalized_start = normalize_timestamp(start_time, "start_time")
    normalized_end = normalize_timestamp(end_time, "end_time")

    if (
        normalized_start is not None
        and normalized_end is not None
        and normalized_start > normalized_end
    ):
        raise ValueError("start_time cannot be later than end_time.")

    conditions = []
    parameters = []

    if deployment_id is not None:
        conditions.append("deployment_id = ?")
        parameters.append(deployment_id)

    if normalized_start is not None:
        conditions.append("evaluated_at >= ?")
        parameters.append(normalized_start)

    if normalized_end is not None:
        conditions.append("evaluated_at <= ?")
        parameters.append(normalized_end)

    query = """
        SELECT *
        FROM model_monitoring_snapshots
    """

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += """
        ORDER BY evaluated_at DESC, created_at DESC
        LIMIT ? OFFSET ?
    """
    parameters.extend([limit, offset])

    connection = deployments.get_database_connection()

    try:
        rows = connection.execute(query, parameters).fetchall()

        return [
            snapshot
            for snapshot in (
                _deserialize_snapshot(row)
                for row in rows
            )
            if snapshot is not None
        ]
    finally:
        connection.close()

def get_monitoring_analytics(
    deployment_id: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> dict:
    """Aggregate historical monitoring snapshots into analytics."""
    def normalize_timestamp(
        value: str | None,
        field_name: str,
    ) -> str | None:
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

    normalized_start = normalize_timestamp(
        start_time,
        "start_time",
    )
    normalized_end = normalize_timestamp(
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

    conditions = []
    parameters = []

    if deployment_id is not None:
        if not isinstance(deployment_id, str) or not deployment_id.strip():
            raise ValueError("Deployment ID must not be empty.")

        conditions.append("deployment_id = ?")
        parameters.append(deployment_id)

    if normalized_start is not None:
        conditions.append("evaluated_at >= ?")
        parameters.append(normalized_start)

    if normalized_end is not None:
        conditions.append("evaluated_at <= ?")
        parameters.append(normalized_end)

    query = """
        SELECT
            deployment_id,
            health_status,
            evaluated_at,
            snapshot_data
        FROM model_monitoring_snapshots
    """

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY evaluated_at ASC"

    connection = deployments.get_database_connection()

    try:
        rows = connection.execute(
            query,
            parameters,
        ).fetchall()
    finally:
        connection.close()

    health_counts = {
        "HEALTHY": 0,
        "WARNING": 0,
        "CRITICAL": 0,
    }
    alert_severity_counts = {
        "CRITICAL": 0,
        "WARNING": 0,
        "INFO": 0,
    }
    recognized_alert_severities = set(alert_severity_counts)
    deployment_counts = {}
    daily_trends = {}
    total_alerts = 0

    for row in rows:
        raw_status = row["health_status"]
        status = (
            raw_status.upper()
            if isinstance(raw_status, str)
            else None
        )

        if status in health_counts:
            health_counts[status] += 1

        deployment_counts[row["deployment_id"]] = (
            deployment_counts.get(row["deployment_id"], 0) + 1
        )

        evaluated_at = row["evaluated_at"]
        try:
            day = datetime.fromisoformat(
                evaluated_at.replace("Z", "+00:00")
            ).date().isoformat()
        except (TypeError, ValueError):
            day = evaluated_at[:10]

        if day not in daily_trends:
            daily_trends[day] = {
                "date": day,
                "snapshot_count": 0,
                "healthy_count": 0,
                "warning_count": 0,
                "critical_count": 0,
                "alert_count": 0,
            }

        daily = daily_trends[day]
        daily["snapshot_count"] += 1
        if status in health_counts:
            status_key = f"{status.lower()}_count"
            daily[status_key] += 1

        try:
            snapshot_data = json.loads(row["snapshot_data"])
        except (TypeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Ignoring malformed snapshot JSON in analytics for snapshot row.",
                exc_info=exc,
            )
            snapshot_data = {}

        if not isinstance(snapshot_data, dict):
            snapshot_data = {}

        alerts = snapshot_data.get("alerts", [])
        if not isinstance(alerts, list):
            alerts = []

        valid_alerts = [
            alert for alert in alerts
            if isinstance(alert, dict)
        ]
        alert_count = len(valid_alerts)
        total_alerts += alert_count
        daily["alert_count"] += alert_count

        for alert in valid_alerts:
            severity = alert.get("severity")
            if not isinstance(severity, str):
                continue

            severity = severity.upper()
            if severity in recognized_alert_severities:
                alert_severity_counts[severity] += 1

    snapshot_count = len(rows)

    return {
        "filters": {
            "deployment_id": deployment_id,
            "start_time": normalized_start,
            "end_time": normalized_end,
        },
        "summary": {
            "snapshot_count": snapshot_count,
            "alert_count": total_alerts,
            "deployment_count": len(deployment_counts),
        },
        "health_distribution": health_counts,
        "alert_severity_distribution": alert_severity_counts,
        "deployment_breakdown": [
            {
                "deployment_id": key,
                "snapshot_count": value,
            }
            for key, value in sorted(deployment_counts.items())
        ],
        "daily_trends": list(daily_trends.values()),
    }

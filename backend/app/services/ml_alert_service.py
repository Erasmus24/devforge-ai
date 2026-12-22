from datetime import datetime, timezone
import hashlib
import json
import logging
from typing import Any
from uuid import uuid4

from app.services import ml_deployment_service as deployments


logger = logging.getLogger(__name__)


ACTIVE_STATUSES = {"OPEN", "ACKNOWLEDGED"}
ALERT_STATUSES = ACTIVE_STATUSES | {"RESOLVED"}
ALERT_SEVERITIES = {"INFO", "WARNING", "CRITICAL"}


def _normalize_timestamp(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required.")

    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO 8601 timestamp.") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone.")

    return parsed.astimezone(timezone.utc).isoformat()


def _fingerprint(
    deployment_id: str,
    code: str,
    metric: str,
) -> str:
    identity = json.dumps(
        [deployment_id, code, metric],
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def initialize_alert_database() -> None:
    connection = deployments.get_database_connection()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_alerts (
                alert_id TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                deployment_id TEXT NOT NULL,
                code TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                metric TEXT,
                value TEXT,
                threshold TEXT,
                status TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                acknowledged_at TEXT,
                resolved_at TEXT,
                alert_data TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_model_alerts_deployment_status
            ON model_alerts(deployment_id, status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_model_alerts_fingerprint_status
            ON model_alerts(fingerprint, status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_model_alerts_last_seen
            ON model_alerts(last_seen_at)
        """)

        connection.commit()
    finally:
        connection.close()


def _alert_from_row(row: Any) -> dict[str, Any]:
    result = dict(row)

    for field_name in ("value", "threshold"):
        raw_value = result[field_name]
        if raw_value is None:
            continue

        try:
            result[field_name] = json.loads(raw_value)
        except (TypeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Ignoring malformed %s JSON for alert %s.",
                field_name,
                result.get("alert_id"),
                exc_info=exc,
            )
            result[field_name] = None

    try:
        alert_data = json.loads(result["alert_data"])
    except (TypeError, json.JSONDecodeError) as exc:
        logger.warning(
            "Ignoring malformed alert_data JSON for alert %s.",
            result.get("alert_id"),
            exc_info=exc,
        )
        alert_data = {}

    if not isinstance(alert_data, dict):
        logger.warning(
            "Ignoring non-object alert_data JSON for alert %s.",
            result.get("alert_id"),
        )
        alert_data = {}

    result["alert_data"] = alert_data

    return result


def synchronize_alerts(
    deployment_id: str,
    alerts: list[dict[str, Any]],
    evaluated_at: str,
) -> dict[str, Any]:
    """Synchronize alerts from one complete health evaluation.

    Existing active conditions are updated rather than duplicated.
    Conditions absent from this evaluation are resolved.
    """
    if not isinstance(deployment_id, str) or not deployment_id.strip():
        raise ValueError("Deployment ID is required.")

    deployment_id = deployment_id.strip()

    if deployments.get_deployment(deployment_id) is None:
        raise ValueError("Deployment not found.")

    if not isinstance(alerts, list):
        raise ValueError("Alerts must be a list.")

    timestamp = _normalize_timestamp(evaluated_at, "evaluated_at")

    prepared: dict[str, dict[str, Any]] = {}

    for alert in alerts:
        if not isinstance(alert, dict):
            raise ValueError("Every alert must be an object.")

        code = alert.get("code")
        severity = alert.get("severity")
        message = alert.get("message")
        metric = alert.get("metric")

        if not isinstance(code, str) or not code.strip():
            raise ValueError("Every alert must have a code.")

        if severity not in ALERT_SEVERITIES:
            raise ValueError("Alert severity must be INFO, WARNING, or CRITICAL.")

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Every alert must have a message.")

        if metric is not None and not isinstance(metric, str):
            raise ValueError("Alert metric must be a string or null.")

        code = code.strip()
        metric = metric.strip() if metric else ""
        fingerprint = _fingerprint(deployment_id, code, metric)

        try:
            value_json = json.dumps(alert.get("value"), allow_nan=False)
            threshold_json = json.dumps(alert.get("threshold"), allow_nan=False)
            alert_json = json.dumps(alert, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Alert data must contain valid JSON values.") from exc

        prepared[fingerprint] = {
            "code": code,
            "severity": severity,
            "message": message.strip(),
            "metric": metric or None,
            "value_json": value_json,
            "threshold_json": threshold_json,
            "alert_json": alert_json,
        }

    connection = deployments.get_database_connection()
    created = 0
    updated = 0
    resolved = 0

    try:
        for fingerprint, alert in prepared.items():
            existing = connection.execute(
                """
                SELECT alert_id, status
                FROM model_alerts
                WHERE fingerprint = ?
                  AND status IN ('OPEN', 'ACKNOWLEDGED')
                ORDER BY first_seen_at DESC
                LIMIT 1
                """,
                (fingerprint,),
            ).fetchone()

            if existing:
                connection.execute(
                    """
                    UPDATE model_alerts
                    SET severity = ?,
                        message = ?,
                        value = ?,
                        threshold = ?,
                        last_seen_at = ?,
                        alert_data = ?
                    WHERE alert_id = ?
                    """,
                    (
                        alert["severity"],
                        alert["message"],
                        alert["value_json"],
                        alert["threshold_json"],
                        timestamp,
                        alert["alert_json"],
                        existing["alert_id"],
                    ),
                )
                updated += 1
            else:
                connection.execute(
                    """
                    INSERT INTO model_alerts (
                        alert_id, fingerprint, deployment_id,
                        code, severity, message, metric,
                        value, threshold, status,
                        first_seen_at, last_seen_at,
                        acknowledged_at, resolved_at, alert_data
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, NULL, NULL, ?)
                    """,
                    (
                        str(uuid4()),
                        fingerprint,
                        deployment_id,
                        alert["code"],
                        alert["severity"],
                        alert["message"],
                        alert["metric"],
                        alert["value_json"],
                        alert["threshold_json"],
                        timestamp,
                        timestamp,
                        alert["alert_json"],
                    ),
                )
                created += 1

        active_rows = connection.execute(
            """
            SELECT alert_id, fingerprint
            FROM model_alerts
            WHERE deployment_id = ?
              AND status IN ('OPEN', 'ACKNOWLEDGED')
            """,
            (deployment_id,),
        ).fetchall()

        seen_fingerprints = set(prepared)

        for row in active_rows:
            if row["fingerprint"] not in seen_fingerprints:
                connection.execute(
                    """
                    UPDATE model_alerts
                    SET status = 'RESOLVED', resolved_at = ?
                    WHERE alert_id = ?
                    """,
                    (timestamp, row["alert_id"]),
                )
                resolved += 1

        connection.commit()

    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return {
        "deployment_id": deployment_id,
        "created": created,
        "updated": updated,
        "resolved": resolved,
        "active_count": len(prepared),
        "evaluated_at": timestamp,
    }


def get_alert(alert_id: str) -> dict[str, Any] | None:
    connection = deployments.get_database_connection()
    try:
        row = connection.execute(
            "SELECT * FROM model_alerts WHERE alert_id = ?",
            (alert_id,),
        ).fetchone()
        return _alert_from_row(row) if row else None
    finally:
        connection.close()


def list_alerts(
    *,
    deployment_id: str | None = None,
    status: str | None = None,
    severity: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 500:
        raise ValueError("Limit must be between 1 and 500.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    if status is not None and status not in ALERT_STATUSES:
        raise ValueError("Invalid alert status.")

    if severity is not None and severity not in ALERT_SEVERITIES:
        raise ValueError("Invalid alert severity.")

    conditions = []
    parameters: list[Any] = []

    if deployment_id is not None:
        if not deployment_id.strip():
            raise ValueError("Deployment ID cannot be empty.")
        conditions.append("deployment_id = ?")
        parameters.append(deployment_id.strip())

    if status is not None:
        conditions.append("status = ?")
        parameters.append(status)

    if severity is not None:
        conditions.append("severity = ?")
        parameters.append(severity)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions
        else ""
    )

    connection = deployments.get_database_connection()
    try:
        rows = connection.execute(
            f"""
            SELECT * FROM model_alerts
            {where_clause}
            ORDER BY last_seen_at DESC, alert_id DESC
            LIMIT ? OFFSET ?
            """,
            (*parameters, limit, offset),
        ).fetchall()

        return [_alert_from_row(row) for row in rows]
    finally:
        connection.close()


def acknowledge_alert(alert_id: str) -> dict[str, Any]:
    if not isinstance(alert_id, str) or not alert_id.strip():
        raise ValueError("Alert ID is required.")

    now = datetime.now(timezone.utc).isoformat()
    connection = deployments.get_database_connection()

    try:
        row = connection.execute(
            "SELECT status FROM model_alerts WHERE alert_id = ?",
            (alert_id.strip(),),
        ).fetchone()

        if row is None:
            raise ValueError("Alert not found.")

        if row["status"] == "RESOLVED":
            raise ValueError("A resolved alert cannot be acknowledged.")

        if row["status"] == "OPEN":
            connection.execute(
                """
                UPDATE model_alerts
                SET status = 'ACKNOWLEDGED', acknowledged_at = ?
                WHERE alert_id = ?
                """,
                (now, alert_id.strip()),
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    result = get_alert(alert_id.strip())
    if result is None:
        raise RuntimeError("Alert disappeared after acknowledgement.")

    return result

import json
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.services import ml_deployment_service as deployments


def initialize_prediction_history_database() -> None:
    """Create persistent prediction history storage."""
    connection = deployments.get_database_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_prediction_history (
                prediction_id TEXT PRIMARY KEY,
                deployment_id TEXT NOT NULL,
                model_name TEXT,
                model_version TEXT,
                input_records TEXT NOT NULL,
                predictions TEXT,
                prediction_count INTEGER NOT NULL,
                execution_time_ms REAL,
                status TEXT NOT NULL,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_prediction_history_deployment
            ON model_prediction_history(deployment_id, created_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_prediction_history_created_at
            ON model_prediction_history(created_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_prediction_history_status
            ON model_prediction_history(status)
        """)

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def create_prediction_record(
    *,
    deployment_id: str,
    model_name: str | None,
    model_version: str | None,
    input_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Persist a prediction attempt before inference begins."""
    now = datetime.now(timezone.utc).isoformat()

    record = {
        "prediction_id": str(uuid4()),
        "deployment_id": deployment_id,
        "model_name": model_name,
        "model_version": model_version,
        "input_records": json.dumps(
            input_records,
            allow_nan=False,
        ),
        "predictions": None,
        "prediction_count": len(input_records),
        "execution_time_ms": None,
        "status": "PENDING",
        "error_message": None,
        "created_at": now,
        "updated_at": now,
    }

    connection = deployments.get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO model_prediction_history (
                prediction_id,
                deployment_id,
                model_name,
                model_version,
                input_records,
                predictions,
                prediction_count,
                execution_time_ms,
                status,
                error_message,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tuple(record.values()),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return _deserialize_prediction_record(record)


def update_prediction_record(
    prediction_id: str,
    *,
    status: str,
    predictions: Any = None,
    execution_time_ms: float | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Update a prediction attempt with its final result."""
    if status not in {"SUCCEEDED", "FAILED"}:
        raise ValueError(
            "Prediction status must be SUCCEEDED or FAILED."
        )

    if status == "SUCCEEDED" and error_message is not None:
        raise ValueError(
            "Successful predictions cannot contain an error message."
        )

    if status == "FAILED":
        predictions = None

    serialized_predictions = (
        json.dumps(predictions, allow_nan=False)
        if predictions is not None
        else None
    )

    now = datetime.now(timezone.utc).isoformat()

    connection = deployments.get_database_connection()

    try:
        cursor = connection.execute(
            """
            UPDATE model_prediction_history
            SET predictions = ?,
                execution_time_ms = ?,
                status = ?,
                error_message = ?,
                updated_at = ?
            WHERE prediction_id = ?
            """,
            (
                serialized_predictions,
                execution_time_ms,
                status,
                error_message[:5000] if error_message else None,
                now,
                prediction_id,
            ),
        )

        if cursor.rowcount == 0:
            raise ValueError("Prediction history record not found.")

        connection.commit()

        row = connection.execute(
            """
            SELECT * FROM model_prediction_history
            WHERE prediction_id = ?
            """,
            (prediction_id,),
        ).fetchone()

        return _deserialize_prediction_record(dict(row))
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _deserialize_prediction_record(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Convert stored JSON fields back into Python values."""
    result = dict(record)
    result["input_records"] = json.loads(result["input_records"])

    if result["predictions"] is not None:
        result["predictions"] = json.loads(result["predictions"])

    return result


def get_prediction_record(
    prediction_id: str,
) -> dict[str, Any] | None:
    """Retrieve one prediction history record."""
    connection = deployments.get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT * FROM model_prediction_history
            WHERE prediction_id = ?
            """,
            (prediction_id,),
        ).fetchone()

        return (
            _deserialize_prediction_record(dict(row))
            if row
            else None
        )
    finally:
        connection.close()


def list_prediction_history(
    *,
    deployment_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Retrieve prediction history with optional deployment filtering."""
    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    connection = deployments.get_database_connection()

    try:
        if deployment_id is None:
            rows = connection.execute(
                """
                SELECT * FROM model_prediction_history
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM model_prediction_history
                WHERE deployment_id = ?
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (deployment_id, limit, offset),
            ).fetchall()

        return [
            _deserialize_prediction_record(dict(row))
            for row in rows
        ]
    finally:
        connection.close()

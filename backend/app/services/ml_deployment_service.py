from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4

from app.services import mlflow_tracking_service as tracking


BASE_DIR = Path(__file__).resolve().parents[2]
DATABASE_DIR = BASE_DIR / "data" / "model_studio"
DATABASE_PATH = DATABASE_DIR / "deployments.db"

DEPLOYMENT_STATUSES = {"ACTIVE", "STOPPED", "FAILED"}
MODEL_ALIASES = {"candidate", "champion"}


def get_database_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_deployment_database() -> None:
    connection = get_database_connection()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_deployments (
                deployment_id TEXT PRIMARY KEY,
                deployment_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                alias TEXT,
                status TEXT NOT NULL,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_model_deployments_created_at
            ON model_deployments(created_at)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_model_deployments_model
            ON model_deployments(model_name, model_version)
        """)
        connection.commit()
    finally:
        connection.close()


def _deployment_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def create_deployment(
    *,
    model_name: str,
    model_version: str,
    deployment_name: str | None = None,
    alias: str | None = None,
) -> dict[str, Any]:
    model_name = model_name.strip()
    model_version = str(model_version).strip()

    if not model_name:
        raise ValueError("Model name is required.")

    if not model_version:
        raise ValueError("Model version is required.")

    if alias is not None and alias not in MODEL_ALIASES:
        raise ValueError("Alias must be 'candidate' or 'champion'.")

    # If an alias is supplied, verify it resolves to this exact version.
    if alias is not None:
        model_details = tracking.get_registered_model_details(
            model_name
        )
        resolved_version = model_details.get("aliases", {}).get(alias)

        if resolved_version is None:
            raise ValueError(
                f"Model alias '{alias}' is not assigned."
            )

        if str(resolved_version) != model_version:
            raise ValueError(
                f"Model alias '{alias}' resolves to version "
                f"{resolved_version}, not version {model_version}."
            )

    # Validate against MLflow before persisting anything.
    version_details = tracking.get_model_version_details(
        model_name,
        model_version,
    )

    if version_details["status"] != "READY":
        raise ValueError(
            f"Model version {model_version} is not READY "
            "and cannot be deployed."
        )

    resolved_name = (
        deployment_name.strip()
        if deployment_name is not None
        else f"{model_name}-v{model_version}"
    )

    if not resolved_name:
        raise ValueError("Deployment name cannot be empty.")

    now = datetime.now(timezone.utc).isoformat()
    deployment = {
        "deployment_id": str(uuid4()),
        "deployment_name": resolved_name,
        "model_name": model_name,
        "model_version": model_version,
        "alias": alias,
        "status": "STOPPED",
        "error_message": None,
        "created_at": now,
        "updated_at": now,
    }

    connection = get_database_connection()
    try:
        connection.execute(
            """
            INSERT INTO model_deployments (
                deployment_id,
                deployment_name,
                model_name,
                model_version,
                alias,
                status,
                error_message,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tuple(deployment.values()),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    return deployment


def get_deployment(deployment_id: str) -> dict[str, Any] | None:
    connection = get_database_connection()
    try:
        row = connection.execute(
            """
            SELECT * FROM model_deployments
            WHERE deployment_id = ?
            """,
            (deployment_id,),
        ).fetchone()
        return _deployment_from_row(row) if row else None
    finally:
        connection.close()


def list_deployments(
    *,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 500:
        raise ValueError("Limit must be between 1 and 500.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    connection = get_database_connection()
    try:
        rows = connection.execute(
            """
            SELECT * FROM model_deployments
            ORDER BY created_at DESC, deployment_id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [_deployment_from_row(row) for row in rows]
    finally:
        connection.close()


def update_deployment_status(
    deployment_id: str,
    status: str,
    error_message: str | None = None,
) -> dict[str, Any]:
    if status not in DEPLOYMENT_STATUSES:
        raise ValueError("Invalid deployment status.")

    now = datetime.now(timezone.utc).isoformat()
    connection = get_database_connection()
    try:
        cursor = connection.execute(
            """
            UPDATE model_deployments
            SET status = ?, error_message = ?, updated_at = ?
            WHERE deployment_id = ?
            """,
            (status, error_message, now, deployment_id),
        )

        if cursor.rowcount == 0:
            raise ValueError("Deployment not found.")

        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    result = get_deployment(deployment_id)
    if result is None:
        raise RuntimeError("Deployment disappeared after update.")
    return result


def delete_deployment(deployment_id: str) -> None:
    connection = get_database_connection()
    try:
        row = connection.execute(
            """
            SELECT status FROM model_deployments
            WHERE deployment_id = ?
            """,
            (deployment_id,),
        ).fetchone()

        if row is None:
            raise ValueError("Deployment not found.")

        if row["status"] == "ACTIVE":
            raise ValueError(
                "Stop the deployment before deleting it."
            )

        connection.execute(
            """
            DELETE FROM model_deployments
            WHERE deployment_id = ?
            """,
            (deployment_id,),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


import json

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.services.execution_store import get_database_connection


def initialize_visual_workflow_database():
    """Create visual workflow storage tables."""

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS visual_workflows (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                nodes_json TEXT NOT NULL,
                edges_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS visual_workflow_runs (
                id TEXT PRIMARY KEY,
                workflow_id TEXT NOT NULL,
                status TEXT NOT NULL,
                input_text TEXT NOT NULL,
                output_text TEXT DEFAULT '',
                node_results_json TEXT NOT NULL,
                error TEXT,
                duration_seconds REAL DEFAULT 0,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                FOREIGN KEY (workflow_id)
                    REFERENCES visual_workflows(id)
                    ON DELETE CASCADE
            )
        """)

        existing_columns = {
            row["name"]
            for row in cursor.execute(
                "PRAGMA table_info(visual_workflow_runs)"
            ).fetchall()
        }

        structured_columns = {
            "input_data_json": "TEXT",
            "has_input_data": "INTEGER NOT NULL DEFAULT 0",
            "output_data_json": "TEXT",
            "has_output_data": "INTEGER NOT NULL DEFAULT 0",
        }

        for column_name, column_definition in structured_columns.items():
            if column_name not in existing_columns:
                cursor.execute(
                    f"ALTER TABLE visual_workflow_runs "
                    f"ADD COLUMN {column_name} {column_definition}"
                )

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_visual_workflow_runs_workflow_id
            ON visual_workflow_runs(workflow_id)
        """)

        connection.commit()

    finally:
        connection.close()


def create_visual_workflow(
    name: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """Save a new visual workflow."""

    workflow_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO visual_workflows (
                id,
                name,
                nodes_json,
                edges_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                workflow_id,
                name,
                json.dumps(nodes),
                json.dumps(edges),
                now,
                now,
            ),
        )

        connection.commit()

    finally:
        connection.close()

    return get_visual_workflow(workflow_id)


def update_visual_workflow(
    workflow_id: str,
    name: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Update an existing visual workflow."""

    now = datetime.now(timezone.utc).isoformat()

    connection = get_database_connection()

    try:
        cursor = connection.execute(
            """
            UPDATE visual_workflows
            SET
                name = ?,
                nodes_json = ?,
                edges_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                name,
                json.dumps(nodes),
                json.dumps(edges),
                now,
                workflow_id,
            ),
        )

        connection.commit()

        if cursor.rowcount == 0:
            return None

    finally:
        connection.close()

    return get_visual_workflow(workflow_id)


def get_visual_workflow(
    workflow_id: str,
) -> dict[str, Any] | None:
    """Retrieve a workflow by ID."""

    connection = get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM visual_workflows
            WHERE id = ?
            """,
            (workflow_id,),
        ).fetchone()

        if row is None:
            return None

        return {
            "workflow_id": row["id"],
            "name": row["name"],
            "nodes": json.loads(row["nodes_json"]),
            "edges": json.loads(row["edges_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    finally:
        connection.close()


def list_visual_workflows() -> list[dict[str, Any]]:
    """Retrieve all saved visual workflows."""

    connection = get_database_connection()

    try:
        rows = connection.execute(
            """
            SELECT
                id,
                name,
                nodes_json,
                edges_json,
                created_at,
                updated_at
            FROM visual_workflows
            ORDER BY updated_at DESC
            """
        ).fetchall()

        return [
            {
                "workflow_id": row["id"],
                "name": row["name"],
                "node_count": len(json.loads(row["nodes_json"])),
                "edge_count": len(json.loads(row["edges_json"])),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    finally:
        connection.close()


def delete_visual_workflow(
    workflow_id: str,
) -> bool:
    """Delete a workflow and its associated execution history."""

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        cursor = connection.execute(
            """
            DELETE FROM visual_workflows
            WHERE id = ?
            """,
            (workflow_id,),
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()


def save_visual_workflow_run(
    workflow_id: str,
    status: str,
    input_text: str,
    output_text: str,
    node_results: list[dict[str, Any]],
    error: str | None,
    duration_seconds: float,
    started_at: str,
    completed_at: str,
    input_data: Any = None,
    has_input_data: bool = False,
    output_data: Any = None,
    has_output_data: bool = False,
) -> str:
    """Persist a visual workflow execution."""

    execution_id = str(uuid4())

    input_data_json = (
        json.dumps(input_data, ensure_ascii=False)
        if has_input_data
        else None
    )
    output_data_json = (
        json.dumps(output_data, ensure_ascii=False)
        if has_output_data
        else None
    )

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO visual_workflow_runs (
                id,
                workflow_id,
                status,
                input_text,
                output_text,
                node_results_json,
                error,
                duration_seconds,
                started_at,
                completed_at,
                input_data_json,
                has_input_data,
                output_data_json,
                has_output_data
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                execution_id,
                workflow_id,
                status,
                input_text,
                output_text,
                json.dumps(node_results, ensure_ascii=False),
                error,
                duration_seconds,
                started_at,
                completed_at,
                input_data_json,
                int(has_input_data),
                output_data_json,
                int(has_output_data),
            ),
        )

        connection.commit()

    finally:
        connection.close()

    return execution_id


def get_visual_workflow_runs(
    workflow_id: str,
) -> list[dict[str, Any]]:
    """Retrieve execution history for a visual workflow."""

    connection = get_database_connection()

    try:
        rows = connection.execute(
            """
            SELECT *
            FROM visual_workflow_runs
            WHERE workflow_id = ?
            ORDER BY started_at DESC
            """,
            (workflow_id,),
        ).fetchall()

        return [
            {
                "execution_id": row["id"],
                "workflow_id": row["workflow_id"],
                "status": row["status"],
                "input": row["input_text"],
                "output": row["output_text"],
                "input_data": (
                    json.loads(row["input_data_json"])
                    if row["has_input_data"]
                    else None
                ),
                "has_input_data": bool(row["has_input_data"]),
                "output_data": (
                    json.loads(row["output_data_json"])
                    if row["has_output_data"]
                    else None
                ),
                "has_output_data": bool(row["has_output_data"]),
                "node_results": json.loads(
                    row["node_results_json"]
                ),
                "error": row["error"],
                "duration_seconds": row["duration_seconds"],
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
            }
            for row in rows
        ]

    finally:
        connection.close()

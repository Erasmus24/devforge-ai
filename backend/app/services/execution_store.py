
import sqlite3
import json

from pathlib import Path
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


# Database location.
BASE_DIR = Path(__file__).resolve().parents[2]

DATABASE_DIR = BASE_DIR / "data"

DATABASE_PATH = DATABASE_DIR / "devforge.db"


def get_database_connection():
    """
    Create and return a SQLite database connection.
    """

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """
    Create the DevForge AI database tables if they
    do not already exist.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        # Store complete workflow executions.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS workflow_executions (
                id TEXT PRIMARY KEY,
                user_request TEXT NOT NULL,
                status TEXT NOT NULL,
                total_agent_executions INTEGER DEFAULT 0,
                successful_agent_executions INTEGER DEFAULT 0,
                failed_agent_executions INTEGER DEFAULT 0,
                total_duration_seconds REAL DEFAULT 0,
                retry_count INTEGER DEFAULT 0,
                final_test_status TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # Store every individual agent execution.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_executions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                execution_id TEXT NOT NULL,
                agent TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_seconds REAL,
                started_at TEXT,
                completed_at TEXT,
                error TEXT,

                FOREIGN KEY (workflow_id)
                REFERENCES workflow_executions(id)
            )
        """)

        # Store individual Docker test attempts.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS test_executions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workflow_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                success INTEGER NOT NULL,
                exit_code INTEGER,
                timed_out INTEGER NOT NULL,
                output TEXT,

                FOREIGN KEY (workflow_id)
                REFERENCES workflow_executions(id)
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_workflow_execution(
    user_request: str,
    agent_history: list[dict[str, Any]],
    test_history: list[dict[str, Any]],
    retry_count: int,
    final_test_status: str,
) -> str:
    """
    Persist a complete workflow execution and its
    associated agent and Docker test records.
    """

    workflow_id = str(uuid4())

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    total_executions = len(agent_history)

    successful_executions = sum(
        1
        for execution in agent_history
        if execution.get("status") == "success"
    )

    failed_executions = sum(
        1
        for execution in agent_history
        if execution.get("status") == "failure"
    )

    total_duration = sum(
        execution.get("duration_seconds", 0)
        for execution in agent_history
    )

    workflow_status = (
        "success"
        if failed_executions == 0 and final_test_status == "passed"
        else "failure"
    )

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO workflow_executions (
                id,
                user_request,
                status,
                total_agent_executions,
                successful_agent_executions,
                failed_agent_executions,
                total_duration_seconds,
                retry_count,
                final_test_status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workflow_id,
                user_request,
                workflow_status,
                total_executions,
                successful_executions,
                failed_executions,
                total_duration,
                retry_count,
                final_test_status,
                created_at,
            ),
        )

        # Persist every agent execution.
        for execution in agent_history:

            cursor.execute(
                """
                INSERT INTO agent_executions (
                    workflow_id,
                    execution_id,
                    agent,
                    status,
                    duration_seconds,
                    started_at,
                    completed_at,
                    error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workflow_id,
                    execution.get("execution_id"),
                    execution.get("agent"),
                    execution.get("status"),
                    execution.get("duration_seconds"),
                    execution.get("started_at"),
                    execution.get("completed_at"),
                    execution.get("error"),
                ),
            )

        # Persist every Docker test attempt.
        for attempt in test_history:

            cursor.execute(
                """
                INSERT INTO test_executions (
                    workflow_id,
                    attempt,
                    success,
                    exit_code,
                    timed_out,
                    output
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    workflow_id,
                    attempt.get("attempt"),
                    int(attempt.get("success", False)),
                    attempt.get("exit_code"),
                    int(attempt.get("timed_out", False)),
                    attempt.get("output", ""),
                ),
            )

        connection.commit()

        return workflow_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_workflow_execution(
    workflow_id: str,
) -> dict[str, Any] | None:
    """
    Retrieve a saved workflow and its execution records.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM workflow_executions
            WHERE id = ?
            """,
            (workflow_id,),
        )

        workflow = cursor.fetchone()

        if workflow is None:
            return None

        workflow_data = dict(workflow)

        cursor.execute(
            """
            SELECT *
            FROM agent_executions
            WHERE workflow_id = ?
            ORDER BY id ASC
            """,
            (workflow_id,),
        )

        workflow_data["agent_executions"] = [
            dict(row)
            for row in cursor.fetchall()
        ]

        cursor.execute(
            """
            SELECT *
            FROM test_executions
            WHERE workflow_id = ?
            ORDER BY attempt ASC
            """,
            (workflow_id,),
        )

        workflow_data["test_executions"] = [
            dict(row)
            for row in cursor.fetchall()
        ]

        return workflow_data

    finally:
        connection.close()

def list_workflow_executions(
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """
    Retrieve workflow execution history,
    newest executions first.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM workflow_executions
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    finally:
        connection.close()
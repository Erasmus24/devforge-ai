import json

from datetime import datetime, timezone
from typing import Any

from app.services.execution_store import get_database_connection
from app.evaluation.models import EvaluationResult


def initialize_evaluation_database():
    """
    Create the evaluation results table.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agent_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id TEXT NOT NULL,
                agent TEXT NOT NULL,
                score REAL NOT NULL,
                passed INTEGER NOT NULL,
                matched_behaviors TEXT NOT NULL,
                missing_behaviors TEXT NOT NULL,
                generated_response TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_evaluation_results(
    results: list[EvaluationResult],
) -> None:
    """
    Persist evaluation results in SQLite.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        for result in results:

            cursor.execute(
                """
                INSERT INTO agent_evaluations (
                    case_id,
                    agent,
                    score,
                    passed,
                    matched_behaviors,
                    missing_behaviors,
                    generated_response,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.case_id,
                    result.agent,
                    result.score,
                    int(result.passed),
                    json.dumps(result.matched_behaviors),
                    json.dumps(result.missing_behaviors),
                    result.generated_response,
                    created_at,
                ),
            )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def list_evaluation_results(
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """
    Retrieve evaluation history, newest first.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM agent_evaluations
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )

        records = []

        for row in cursor.fetchall():

            record = dict(row)

            record["passed"] = bool(record["passed"])
            record["matched_behaviors"] = json.loads(
                record["matched_behaviors"]
            )
            record["missing_behaviors"] = json.loads(
                record["missing_behaviors"]
            )

            records.append(record)

        return records

    finally:
        connection.close()


def get_evaluation_analytics(
    agent: str | None = None,
) -> dict[str, Any]:
    """
    Calculate evaluation performance statistics.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        if agent:
            cursor.execute(
                """
                SELECT
                    COUNT(*) AS total_evaluations,
                    SUM(passed) AS passed_evaluations,
                    SUM(CASE WHEN passed = 0 THEN 1 ELSE 0 END)
                        AS failed_evaluations,
                    AVG(score) AS average_score
                FROM agent_evaluations
                WHERE agent = ?
                """,
                (agent,),
            )
        else:
            cursor.execute("""
                SELECT
                    COUNT(*) AS total_evaluations,
                    SUM(passed) AS passed_evaluations,
                    SUM(CASE WHEN passed = 0 THEN 1 ELSE 0 END)
                        AS failed_evaluations,
                    AVG(score) AS average_score
                FROM agent_evaluations
            """)

        row = dict(cursor.fetchone())

        total = row["total_evaluations"] or 0
        passed = row["passed_evaluations"] or 0
        failed = row["failed_evaluations"] or 0

        return {
            "agent": agent or "all",
            "total_evaluations": total,
            "passed_evaluations": passed,
            "failed_evaluations": failed,
            "pass_rate": round(
                passed / total * 100, 2
            ) if total else 0,
            "average_score": round(
                row["average_score"] or 0, 2
            ),
        }

    finally:
        connection.close()
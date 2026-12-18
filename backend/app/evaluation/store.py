
import json

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.services.execution_store import get_database_connection
from app.evaluation.models import EvaluationResult


def initialize_evaluation_database():
    """
    Create behaviour-based and executable evaluation tables.
    Existing evaluation records are preserved.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        # Existing behaviour-based evaluation table.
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

        # Store complete executable evaluation runs.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_evaluation_runs (
                id TEXT PRIMARY KEY,
                agent TEXT NOT NULL,
                total_cases INTEGER NOT NULL,
                passed_cases INTEGER NOT NULL,
                failed_cases INTEGER NOT NULL,
                pass_rate REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Store individual executable evaluation results.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_evaluation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                case_id TEXT NOT NULL,
                agent TEXT NOT NULL,
                category TEXT NOT NULL,
                passed INTEGER NOT NULL,
                exit_code INTEGER,
                timed_out INTEGER NOT NULL,
                output TEXT NOT NULL,
                error TEXT,
                generated_code TEXT,
                generated_tests TEXT,

                FOREIGN KEY (run_id)
                REFERENCES code_evaluation_runs(id)
                ON DELETE CASCADE
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_code_evaluation_runs_created_at
            ON code_evaluation_runs(created_at)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_code_evaluation_results_run_id
            ON code_evaluation_results(run_id)
        """)

        connection.commit()

    finally:
        connection.close()


def save_evaluation_results(
    results: list[EvaluationResult],
) -> None:
    """
    Persist behaviour-based evaluation results in SQLite.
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
    Retrieve behaviour-based evaluation history, newest first.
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
    Calculate behaviour-based evaluation statistics.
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


def save_code_evaluation_run(
    results: list[Any],
) -> dict[str, Any]:
    """
    Persist an executable evaluation run and all its
    individual case results in a single transaction.
    """

    run_id = str(uuid4())

    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    total_cases = len(results)

    passed_cases = sum(
        1 for result in results if result.passed
    )

    failed_cases = total_cases - passed_cases

    pass_rate = (
        passed_cases / total_cases * 100
        if total_cases else 0
    )

    agent = results[0].agent if results else "coding"

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("PRAGMA foreign_keys = ON")

        cursor.execute(
            """
            INSERT INTO code_evaluation_runs (
                id,
                agent,
                total_cases,
                passed_cases,
                failed_cases,
                pass_rate,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                agent,
                total_cases,
                passed_cases,
                failed_cases,
                round(pass_rate, 2),
                created_at,
            ),
        )

        for result in results:

            cursor.execute(
                """
                INSERT INTO code_evaluation_results (
                    run_id,
                    case_id,
                    agent,
                    category,
                    passed,
                    exit_code,
                    timed_out,
                    output,
                    error,
                    generated_code,
                    generated_tests
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    result.case_id,
                    result.agent,
                    result.category,
                    int(result.passed),
                    result.exit_code,
                    int(result.timed_out),
                    result.output,
                    result.error,
                    result.generated_code,
                    result.generated_tests,
                ),
            )

        connection.commit()

        return {
            "run_id": run_id,
            "agent": agent,
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "failed_cases": failed_cases,
            "pass_rate": round(pass_rate, 2),
            "created_at": created_at,
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def list_code_evaluation_runs(
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """
    Retrieve executable evaluation runs, newest first.
    Includes total count for pagination.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT COUNT(*) AS total
            FROM code_evaluation_runs
        """)

        total = cursor.fetchone()["total"]

        cursor.execute(
            """
            SELECT *
            FROM code_evaluation_runs
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "runs": [
                dict(row)
                for row in cursor.fetchall()
            ],
        }

    finally:
        connection.close()


def get_code_evaluation_run(
    run_id: str,
) -> dict[str, Any] | None:
    """
    Retrieve one executable evaluation run and
    all its individual case results.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM code_evaluation_runs
            WHERE id = ?
            """,
            (run_id,),
        )

        run = cursor.fetchone()

        if run is None:
            return None

        run_data = dict(run)

        cursor.execute(
            """
            SELECT *
            FROM code_evaluation_results
            WHERE run_id = ?
            ORDER BY id ASC
            """,
            (run_id,),
        )

        results = []

        for row in cursor.fetchall():

            result = dict(row)

            result["passed"] = bool(result["passed"])
            result["timed_out"] = bool(result["timed_out"])

            results.append(result)

        run_data["results"] = results

        return run_data

    finally:
        connection.close()


def get_code_evaluation_analytics() -> dict[str, Any]:
    """
    Calculate historical executable evaluation metrics.
    """

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total_runs,
                SUM(total_cases) AS total_cases,
                SUM(passed_cases) AS passed_cases,
                SUM(failed_cases) AS failed_cases,
                AVG(pass_rate) AS average_run_pass_rate
            FROM code_evaluation_runs
        """)

        row = dict(cursor.fetchone())

        total_runs = row["total_runs"] or 0
        total_cases = row["total_cases"] or 0
        passed_cases = row["passed_cases"] or 0
        failed_cases = row["failed_cases"] or 0

        overall_pass_rate = (
            passed_cases / total_cases * 100
            if total_cases else 0
        )

        cursor.execute("""
            SELECT
                date(created_at) AS evaluation_date,
                COUNT(*) AS total_runs,
                SUM(total_cases) AS total_cases,
                SUM(passed_cases) AS passed_cases,
                SUM(failed_cases) AS failed_cases
            FROM code_evaluation_runs
            GROUP BY date(created_at)
            ORDER BY evaluation_date ASC
        """)

        daily_trends = [
            dict(record)
            for record in cursor.fetchall()
        ]

        return {
            "total_runs": total_runs,
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "failed_cases": failed_cases,
            "overall_pass_rate": round(
                overall_pass_rate, 2
            ),
            "average_run_pass_rate": round(
                row["average_run_pass_rate"] or 0, 2
            ),
            "daily_trends": daily_trends,
        }

    finally:
        connection.close()

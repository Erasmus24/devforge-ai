import json
import uuid
from datetime import datetime, timezone
from typing import Any

from app.services.execution_store import get_database_connection


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def initialize_evaluation_lab_database() -> None:
    """Create the independent AI Studio Evaluation Lab tables."""

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_studio_evaluation_runs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN (
                        'running',
                        'completed',
                        'completed_with_errors',
                        'failed'
                    )
                ),
                selected_models_json TEXT NOT NULL,
                test_cases_json TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                total_cases INTEGER NOT NULL,
                total_results INTEGER NOT NULL DEFAULT 0,
                failed_results INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                completed_at TEXT
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_studio_evaluation_results (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                case_id TEXT NOT NULL,
                case_name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('success', 'failed', 'timeout')
                ),
                response TEXT,
                score REAL,
                passed INTEGER,
                matched_phrases_json TEXT NOT NULL,
                missing_phrases_json TEXT NOT NULL,
                reference_answer TEXT,
                generation_id TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                duration_ms REAL,
                error_category TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (run_id)
                    REFERENCES ai_studio_evaluation_runs(id)
                    ON DELETE CASCADE
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_ai_studio_eval_runs_created
            ON ai_studio_evaluation_runs(created_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_ai_studio_eval_results_run
            ON ai_studio_evaluation_results(run_id, created_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_ai_studio_eval_results_generation
            ON ai_studio_evaluation_results(generation_id)
            """
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def create_evaluation_run(
    name: str,
    selected_models: list[str],
    test_cases: list[dict[str, Any]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    created_at = _now()

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO ai_studio_evaluation_runs (
                id, name, status, selected_models_json,
                test_cases_json, settings_json, total_cases,
                created_at
            )
            VALUES (?, ?, 'running', ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                name,
                _json(selected_models),
                _json(test_cases),
                _json(settings),
                len(test_cases),
                created_at,
            ),
        )
        connection.commit()

        return {
            "id": run_id,
            "name": name,
            "status": "running",
            "selected_models": selected_models,
            "total_cases": len(test_cases),
            "created_at": created_at,
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def record_evaluation_result(
    run_id: str,
    case_id: str,
    case_name: str,
    model_id: str,
    status: str,
    response: str | None = None,
    score: float | None = None,
    passed: bool | None = None,
    matched_phrases: list[str] | None = None,
    missing_phrases: list[str] | None = None,
    reference_answer: str | None = None,
    generation_id: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    duration_ms: float | None = None,
    error_category: str | None = None,
) -> dict[str, Any]:
    if status not in {"success", "failed", "timeout"}:
        raise ValueError("Unsupported evaluation result status.")

    result_id = str(uuid.uuid4())
    created_at = _now()

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute(
            """
            INSERT INTO ai_studio_evaluation_results (
                id, run_id, case_id, case_name, model_id, status,
                response, score, passed, matched_phrases_json,
                missing_phrases_json, reference_answer, generation_id,
                input_tokens, output_tokens, total_tokens, duration_ms,
                error_category, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result_id,
                run_id,
                case_id,
                case_name,
                model_id,
                status,
                response,
                score,
                None if passed is None else int(passed),
                _json(matched_phrases or []),
                _json(missing_phrases or []),
                reference_answer,
                generation_id,
                input_tokens,
                output_tokens,
                total_tokens,
                duration_ms,
                error_category,
                created_at,
            ),
        )

        connection.execute(
            """
            UPDATE ai_studio_evaluation_runs
            SET total_results = total_results + 1,
                failed_results = failed_results + ?
            WHERE id = ?
            """,
            (int(status != "success"), run_id),
        )

        connection.commit()

        return {
            "id": result_id,
            "run_id": run_id,
            "case_id": case_id,
            "model_id": model_id,
            "status": status,
            "score": score,
            "passed": passed,
            "generation_id": generation_id,
            "created_at": created_at,
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def complete_evaluation_run(run_id: str, status: str) -> None:
    if status not in {"completed", "completed_with_errors", "failed"}:
        raise ValueError("Unsupported evaluation run status.")

    connection = get_database_connection()

    try:
        connection.execute(
            """
            UPDATE ai_studio_evaluation_runs
            SET status = ?, completed_at = ?
            WHERE id = ?
            """,
            (status, _now(), run_id),
        )
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def _deserialize_run(row: Any) -> dict[str, Any]:
    result = dict(row)
    result["selected_models"] = json.loads(
        result.pop("selected_models_json")
    )
    result["test_cases"] = json.loads(
        result.pop("test_cases_json")
    )
    result["settings"] = json.loads(
        result.pop("settings_json")
    )
    return result


def _deserialize_result(row: Any) -> dict[str, Any]:
    result = dict(row)
    result["matched_phrases"] = json.loads(
        result.pop("matched_phrases_json")
    )
    result["missing_phrases"] = json.loads(
        result.pop("missing_phrases_json")
    )
    if result["passed"] is not None:
        result["passed"] = bool(result["passed"])
    return result


def get_evaluation_run(run_id: str) -> dict[str, Any] | None:
    connection = get_database_connection()

    try:
        run = connection.execute(
            """
            SELECT *
            FROM ai_studio_evaluation_runs
            WHERE id = ?
            """,
            (run_id,),
        ).fetchone()

        if run is None:
            return None

        results = connection.execute(
            """
            SELECT *
            FROM ai_studio_evaluation_results
            WHERE run_id = ?
            ORDER BY created_at, case_id, model_id
            """,
            (run_id,),
        ).fetchall()

        result = _deserialize_run(run)
        result["results"] = [
            _deserialize_result(row) for row in results
        ]
        return result

    finally:
        connection.close()


def list_evaluation_runs(limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    connection = get_database_connection()

    try:
        rows = connection.execute(
            """
            SELECT *
            FROM ai_studio_evaluation_runs
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

        return [_deserialize_run(row) for row in rows]

    finally:
        connection.close()
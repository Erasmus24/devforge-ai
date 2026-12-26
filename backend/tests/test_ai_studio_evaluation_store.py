import sqlite3

import pytest

from app.services import ai_studio_evaluation_store as store


@pytest.fixture
def isolated_evaluation_database(tmp_path, monkeypatch):
    database_path = tmp_path / "test_evaluation_lab.db"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        store,
        "get_database_connection",
        get_test_connection,
    )

    store.initialize_evaluation_lab_database()

    return database_path


def _create_run():
    return store.create_evaluation_run(
        name="Model comparison baseline",
        selected_models=[
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
        ],
        test_cases=[
            {
                "id": "case-1",
                "name": "Explain Python",
                "prompt": "Explain Python briefly.",
                "required_phrases": ["programming language"],
                "reference_answer": None,
            }
        ],
        settings={
            "temperature": 0.2,
            "max_output_tokens": 512,
        },
    )


def test_initialize_evaluation_lab_database_creates_tables(
    isolated_evaluation_database,
):
    connection = sqlite3.connect(isolated_evaluation_database)

    try:
        tables = {
            row[0]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            ).fetchall()
        }
    finally:
        connection.close()

    assert "ai_studio_evaluation_runs" in tables
    assert "ai_studio_evaluation_results" in tables


def test_create_evaluation_run_persists_configuration(
    isolated_evaluation_database,
):
    run = _create_run()

    assert run["id"]
    assert run["status"] == "running"
    assert run["total_cases"] == 1
    assert run["selected_models"] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]

    stored = store.get_evaluation_run(run["id"])

    assert stored is not None
    assert stored["name"] == "Model comparison baseline"
    assert stored["status"] == "running"
    assert stored["test_cases"][0]["prompt"] == (
        "Explain Python briefly."
    )
    assert stored["settings"]["temperature"] == 0.2
    assert stored["results"] == []


def test_record_evaluation_result_persists_success_and_usage(
    isolated_evaluation_database,
):
    run = _create_run()

    result = store.record_evaluation_result(
        run_id=run["id"],
        case_id="case-1",
        case_name="Explain Python",
        model_id="gemini-3.8-flash",
        status="success",
        response="Python is a programming language.",
        score=100,
        passed=True,
        matched_phrases=["programming language"],
        generation_id="generation-001",
        input_tokens=20,
        output_tokens=35,
        total_tokens=55,
        duration_ms=850.5,
    )

    assert result["id"]
    assert result["generation_id"] == "generation-001"

    stored = store.get_evaluation_run(run["id"])
    assert stored["total_results"] == 1
    assert stored["failed_results"] == 0

    saved_result = stored["results"][0]
    assert saved_result["response"] == (
        "Python is a programming language."
    )
    assert saved_result["score"] == 100
    assert saved_result["passed"] is True
    assert saved_result["matched_phrases"] == [
        "programming language"
    ]
    assert saved_result["input_tokens"] == 20
    assert saved_result["output_tokens"] == 35
    assert saved_result["total_tokens"] == 55
    assert saved_result["duration_ms"] == 850.5


def test_record_failed_result_preserves_nullable_score(
    isolated_evaluation_database,
):
    run = _create_run()

    store.record_evaluation_result(
        run_id=run["id"],
        case_id="case-1",
        case_name="Explain Python",
        model_id="gemini-3.5-flash-lite",
        status="timeout",
        error_category="timeout",
        generation_id="generation-timeout",
    )

    stored = store.get_evaluation_run(run["id"])
    result = stored["results"][0]

    assert result["status"] == "timeout"
    assert result["score"] is None
    assert result["passed"] is None
    assert result["response"] is None
    assert result["error_category"] == "timeout"
    assert stored["failed_results"] == 1


def test_complete_evaluation_run_updates_status(
    isolated_evaluation_database,
):
    run = _create_run()

    store.complete_evaluation_run(
        run["id"],
        "completed_with_errors",
    )

    stored = store.get_evaluation_run(run["id"])

    assert stored["status"] == "completed_with_errors"
    assert stored["completed_at"] is not None


def test_list_evaluation_runs_returns_newest_first(
    isolated_evaluation_database,
):
    first = _create_run()
    second = store.create_evaluation_run(
        name="Second run",
        selected_models=["gemini-3.8-flash"],
        test_cases=[],
        settings={},
    )

    runs = store.list_evaluation_runs(limit=10)

    assert len(runs) == 2
    assert runs[0]["id"] == second["id"]
    assert runs[1]["id"] == first["id"]


def test_get_unknown_evaluation_run_returns_none(
    isolated_evaluation_database,
):
    assert store.get_evaluation_run("missing-run") is None


def test_record_result_rejects_unknown_status(
    isolated_evaluation_database,
):
    run = _create_run()

    with pytest.raises(ValueError, match="Unsupported"):
        store.record_evaluation_result(
            run_id=run["id"],
            case_id="case-1",
            case_name="Explain Python",
            model_id="gemini-3.8-flash",
            status="unknown",
        )


def test_record_result_rejects_unknown_run(
    isolated_evaluation_database,
):
    with pytest.raises(sqlite3.IntegrityError):
        store.record_evaluation_result(
            run_id="missing-run",
            case_id="case-1",
            case_name="Explain Python",
            model_id="gemini-3.8-flash",
            status="failed",
        )


def test_complete_run_rejects_unknown_status(
    isolated_evaluation_database,
):
    run = _create_run()

    with pytest.raises(ValueError, match="Unsupported"):
        store.complete_evaluation_run(run["id"], "unknown")
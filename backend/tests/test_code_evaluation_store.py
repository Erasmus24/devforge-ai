
import sqlite3

import pytest

from app.evaluation.code_evaluation_service import (
    CodeEvaluationCaseResult,
)
from app.evaluation.store import (
    initialize_evaluation_database,
    save_code_evaluation_run,
    list_code_evaluation_runs,
    get_code_evaluation_run,
    get_code_evaluation_analytics,
)
import app.evaluation.store as evaluation_store


@pytest.fixture
def temporary_database(tmp_path, monkeypatch):
    """
    Provide an isolated SQLite database for each test.
    """

    database_path = tmp_path / "test_devforge.db"

    def get_test_connection():
        connection = sqlite3.connect(
            database_path,
            timeout=30,
        )

        connection.row_factory = sqlite3.Row

        return connection

    monkeypatch.setattr(
        evaluation_store,
        "get_database_connection",
        get_test_connection,
    )

    initialize_evaluation_database()

    return database_path


def create_sample_results():
    """
    Create representative executable evaluation results.
    """

    return [
        CodeEvaluationCaseResult(
            case_id="code-test-001",
            agent="coding",
            category="function_generation",
            passed=True,
            exit_code=0,
            output="2 passed in 0.05s",
            timed_out=False,
            generated_code="def add(a, b): return a + b",
            generated_tests="def test_add(): assert add(2, 3) == 5",
        ),
        CodeEvaluationCaseResult(
            case_id="code-test-002",
            agent="coding",
            category="error_handling",
            passed=False,
            exit_code=1,
            output="AssertionError",
            timed_out=False,
            error="One test failed.",
            generated_code="def divide(a, b): return a / b",
            generated_tests="def test_divide(): assert divide(4, 2) == 2",
        ),
    ]


def test_code_evaluation_run_is_saved_and_retrieved(
    temporary_database,
):
    results = create_sample_results()

    saved_run = save_code_evaluation_run(results)

    assert saved_run["total_cases"] == 2
    assert saved_run["passed_cases"] == 1
    assert saved_run["failed_cases"] == 1
    assert saved_run["pass_rate"] == 50.0
    assert saved_run["run_id"]

    retrieved_run = get_code_evaluation_run(
        saved_run["run_id"]
    )

    assert retrieved_run is not None
    assert retrieved_run["id"] == saved_run["run_id"]
    assert len(retrieved_run["results"]) == 2

    first_result = retrieved_run["results"][0]

    assert first_result["case_id"] == "code-test-001"
    assert first_result["passed"] is True
    assert first_result["generated_code"] == (
        "def add(a, b): return a + b"
    )

    second_result = retrieved_run["results"][1]

    assert second_result["case_id"] == "code-test-002"
    assert second_result["passed"] is False
    assert second_result["error"] == "One test failed."


def test_code_evaluation_run_history_supports_pagination(
    temporary_database,
):
    first_run = save_code_evaluation_run(
        create_sample_results()
    )

    second_run = save_code_evaluation_run(
        create_sample_results()
    )

    history = list_code_evaluation_runs(
        limit=1,
        offset=0,
    )

    assert history["total"] == 2
    assert history["limit"] == 1
    assert len(history["runs"]) == 1

    assert history["runs"][0]["id"] == second_run["run_id"]


def test_code_evaluation_run_returns_none_when_missing(
    temporary_database,
):
    result = get_code_evaluation_run(
        "missing-evaluation-run"
    )

    assert result is None


def test_code_evaluation_analytics_returns_valid_metrics(
    temporary_database,
):
    save_code_evaluation_run(
        create_sample_results()
    )

    save_code_evaluation_run(
        create_sample_results()
    )

    analytics = get_code_evaluation_analytics()

    assert analytics["total_runs"] == 2
    assert analytics["total_cases"] == 4
    assert analytics["passed_cases"] == 2
    assert analytics["failed_cases"] == 2
    assert analytics["overall_pass_rate"] == 50.0
    assert analytics["average_run_pass_rate"] == 50.0
    assert len(analytics["daily_trends"]) >= 1

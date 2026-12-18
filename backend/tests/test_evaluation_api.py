
import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api import evaluation as evaluation_api
from app.evaluation.code_evaluation_service import (
    CodeEvaluationCaseResult,
)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def create_sample_results():
    return [
        CodeEvaluationCaseResult(
            case_id="api-test-001",
            agent="coding",
            category="function_generation",
            passed=True,
            exit_code=0,
            output="4 passed",
            timed_out=False,
            generated_code="def add(a, b): return a + b",
            generated_tests="def test_add(): assert add(2, 3) == 5",
        ),
        CodeEvaluationCaseResult(
            case_id="api-test-002",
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


def test_code_correctness_endpoint_persists_evaluation(
    client,
    monkeypatch,
):
    results = create_sample_results()

    monkeypatch.setattr(
        evaluation_api,
        "run_code_correctness_evaluations",
        lambda: None,
    )

    async def mock_evaluation():
        return results

    monkeypatch.setattr(
        evaluation_api,
        "run_code_correctness_evaluations",
        mock_evaluation,
    )

    saved_run = {
        "run_id": "test-run-001",
        "agent": "coding",
        "total_cases": 2,
        "passed_cases": 1,
        "failed_cases": 1,
        "pass_rate": 50.0,
        "created_at": "2026-12-18T10:00:00+00:00",
    }

    saved_calls = []

    def mock_save(results):
        saved_calls.append(results)
        return saved_run

    monkeypatch.setattr(
        evaluation_api,
        "save_code_evaluation_run",
        mock_save,
    )

    response = client.post(
        "/api/evaluation/code-correctness"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["evaluation_type"] == (
        "executable_code_correctness"
    )
    assert data["run_id"] == "test-run-001"
    assert data["total_cases"] == 2
    assert data["passed_cases"] == 1
    assert data["failed_cases"] == 1
    assert data["pass_rate"] == 50.0
    assert len(data["results"]) == 2

    assert len(saved_calls) == 1
    assert saved_calls[0] == results


def test_code_correctness_history_endpoint(
    client,
    monkeypatch,
):
    expected_history = {
        "total": 2,
        "limit": 1,
        "offset": 0,
        "runs": [
            {
                "id": "test-run-002",
                "agent": "coding",
                "total_cases": 2,
                "passed_cases": 2,
                "failed_cases": 0,
                "pass_rate": 100.0,
                "created_at": "2026-12-18T10:00:00+00:00",
            }
        ],
    }

    def mock_history(limit, offset):
        return {
            **expected_history,
            "limit": limit,
            "offset": offset,
        }

    monkeypatch.setattr(
        evaluation_api,
        "list_code_evaluation_runs",
        mock_history,
    )

    response = client.get(
        "/api/evaluation/code-correctness/history"
        "?limit=1&offset=0"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert data["limit"] == 1
    assert data["offset"] == 0
    assert len(data["runs"]) == 1
    assert data["runs"][0]["id"] == "test-run-002"


def test_code_correctness_history_rejects_invalid_pagination(
    client,
):
    response = client.get(
        "/api/evaluation/code-correctness/history"
        "?limit=500"
    )

    assert response.status_code == 422


def test_code_correctness_run_endpoint(
    client,
    monkeypatch,
):
    expected_run = {
        "id": "test-run-001",
        "agent": "coding",
        "total_cases": 2,
        "passed_cases": 1,
        "failed_cases": 1,
        "pass_rate": 50.0,
        "created_at": "2026-12-18T10:00:00+00:00",
        "results": [
            {
                "case_id": "api-test-001",
                "passed": True,
                "timed_out": False,
            }
        ],
    }

    monkeypatch.setattr(
        evaluation_api,
        "get_code_evaluation_run",
        lambda run_id: expected_run,
    )

    response = client.get(
        "/api/evaluation/code-correctness/history/test-run-001"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == "test-run-001"
    assert len(data["results"]) == 1
    assert data["results"][0]["passed"] is True


def test_code_correctness_run_returns_404_when_missing(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        evaluation_api,
        "get_code_evaluation_run",
        lambda run_id: None,
    )

    response = client.get(
        "/api/evaluation/code-correctness/history/missing-run"
    )

    assert response.status_code == 404
    assert "was not found" in response.json()["detail"]


def test_code_correctness_analytics_endpoint(
    client,
    monkeypatch,
):
    expected_analytics = {
        "total_runs": 3,
        "total_cases": 6,
        "passed_cases": 5,
        "failed_cases": 1,
        "overall_pass_rate": 83.33,
        "average_run_pass_rate": 80.0,
        "daily_trends": [
            {
                "evaluation_date": "2026-12-18",
                "total_runs": 3,
                "total_cases": 6,
                "passed_cases": 5,
                "failed_cases": 1,
            }
        ],
    }

    monkeypatch.setattr(
        evaluation_api,
        "get_code_evaluation_analytics",
        lambda: expected_analytics,
    )

    response = client.get(
        "/api/evaluation/code-correctness/analytics"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_runs"] == 3
    assert data["total_cases"] == 6
    assert data["passed_cases"] == 5
    assert data["failed_cases"] == 1
    assert data["overall_pass_rate"] == 83.33
    assert len(data["daily_trends"]) == 1

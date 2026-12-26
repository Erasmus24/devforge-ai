import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import main
from app.api import ai_studio_evaluations as evaluations_api
from app.services import (
    ai_studio_evaluation_store,
    usage_analytics_store,
)


@pytest.fixture
def evaluation_client(tmp_path, monkeypatch):
    database_path = tmp_path / "test_evaluation_lab.db"

    def get_test_connection():
        connection = sqlite3.connect(
            database_path,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        ai_studio_evaluation_store,
        "get_database_connection",
        get_test_connection,
    )
    monkeypatch.setattr(
        usage_analytics_store,
        "get_database_connection",
        get_test_connection,
    )

    # Disable unrelated application startup and shutdown handlers.
    monkeypatch.setattr(main.app.router, "on_startup", [])
    monkeypatch.setattr(main.app.router, "on_shutdown", [])

    # Initialize only the databases required by Evaluation Lab tests.
    usage_analytics_store.initialize_usage_database()
    ai_studio_evaluation_store.initialize_evaluation_lab_database()

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def valid_evaluation_payload():
    return {
        "name": "Model comparison test",
        "model_ids": [
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
        ],
        "test_cases": [
            {
                "id": "case-001",
                "name": "Explain Python",
                "prompt": "Explain Python briefly.",
                "required_phrases": [
                    "programming language",
                    "readable",
                ],
                "reference_answer": (
                    "Python is a readable programming language."
                ),
            }
        ],
        "temperature": 0.2,
        "max_output_tokens": 256,
    }

def test_evaluation_run_compares_models_and_persists_results(
    evaluation_client,
    valid_evaluation_payload,
    monkeypatch,
):
    calls = []

    async def mock_generate_playground_response(**kwargs):
        calls.append(kwargs)

        answers = {
            "gemini-3.8-flash": (
                "Python is a readable programming language."
            ),
            "gemini-3.5-flash-lite": (
                "Python is a programming language."
            ),
        }

        return {
            "answer": answers[kwargs["model_id"]],
            "model_id": kwargs["model_id"],
            "provider": "Gemini",
            "strategy": "selected",
            "generation_id": f"generation-{kwargs['model_id']}",
            "attempts": [
                {
                    "attempt_number": 1,
                    "model_id": kwargs["model_id"],
                    "status": "success",
                    "input_tokens": 20,
                    "output_tokens": 30,
                    "total_tokens": 50,
                    "duration_ms": 500,
                }
            ],
        }

    persisted_attempts = []

    def mock_persist_playground_attempts(**kwargs):
        persisted_attempts.append(kwargs)

    monkeypatch.setattr(
        evaluations_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )
    monkeypatch.setattr(
        evaluations_api,
        "_persist_playground_attempts",
        mock_persist_playground_attempts,
    )

    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=valid_evaluation_payload,
    )

    assert response.status_code == 200

    run = response.json()

    assert run["status"] == "completed"
    assert run["total_cases"] == 1
    assert run["total_results"] == 2
    assert run["failed_results"] == 0
    assert len(run["results"]) == 2

    results = {
        result["model_id"]: result
        for result in run["results"]
    }

    first = results["gemini-3.8-flash"]
    second = results["gemini-3.5-flash-lite"]

    assert first["status"] == "success"
    assert first["score"] == 100
    assert first["passed"] is True
    assert first["matched_phrases"] == [
        "programming language",
        "readable",
    ]

    assert second["status"] == "success"
    assert second["score"] == 50
    assert second["passed"] is False
    assert second["missing_phrases"] == ["readable"]

    assert [call["model_id"] for call in calls] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]

    assert all(
        call["model_id"] in valid_evaluation_payload["model_ids"]
        for call in calls
    )

    assert len(persisted_attempts) == 2
    assert all(
        item["source"] == "evaluation_lab"
        for item in persisted_attempts
    )


def test_failed_model_does_not_stop_remaining_comparisons(
    evaluation_client,
    valid_evaluation_payload,
    monkeypatch,
):
    calls = []

    async def mock_generate(**kwargs):
        model_id = kwargs["model_id"]
        calls.append(model_id)

        if model_id == "gemini-3.8-flash":
            error = RuntimeError("Simulated model failure")
            error.playground_generation_id = "generation-failed"
            error.playground_attempts = [
                {
                    "attempt_number": 1,
                    "model_id": model_id,
                    "status": "failed",
                    "error_category": "generation_error",
                }
            ]
            raise error

        return {
            "answer": "Python is a readable programming language.",
            "model_id": model_id,
            "generation_id": "generation-success",
            "attempts": [
                {
                    "attempt_number": 1,
                    "model_id": model_id,
                    "status": "success",
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                    "duration_ms": 400,
                }
            ],
        }

    monkeypatch.setattr(
        evaluations_api,
        "generate_playground_response",
        mock_generate,
    )
    monkeypatch.setattr(
        evaluations_api,
        "_persist_playground_attempts",
        lambda **kwargs: None,
    )

    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=valid_evaluation_payload,
    )

    assert response.status_code == 200

    run = response.json()
    results = {item["model_id"]: item for item in run["results"]}

    assert calls == valid_evaluation_payload["model_ids"]
    assert run["status"] == "completed_with_errors"
    assert run["total_results"] == 2
    assert run["failed_results"] == 1
    assert results["gemini-3.8-flash"]["status"] == "failed"
    assert results["gemini-3.8-flash"]["score"] is None
    assert results["gemini-3.5-flash-lite"]["status"] == "success"


def test_evaluation_runs_can_be_listed_and_retrieved(
    evaluation_client,
    valid_evaluation_payload,
    monkeypatch,
):
    async def mock_generate(**kwargs):
        return {
            "answer": "Python is a readable programming language.",
            "model_id": kwargs["model_id"],
            "generation_id": f"generation-{kwargs['model_id']}",
            "attempts": [],
        }

    monkeypatch.setattr(
        evaluations_api,
        "generate_playground_response",
        mock_generate,
    )
    monkeypatch.setattr(
        evaluations_api,
        "_persist_playground_attempts",
        lambda **kwargs: None,
    )

    create_response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=valid_evaluation_payload,
    )

    assert create_response.status_code == 200
    run_id = create_response.json()["id"]

    list_response = evaluation_client.get(
        "/api/ai-studio/evaluations/runs"
    )

    assert list_response.status_code == 200
    listing = list_response.json()

    assert listing["limit"] == 20
    assert listing["offset"] == 0
    assert any(item["id"] == run_id for item in listing["items"])

    detail_response = evaluation_client.get(
        f"/api/ai-studio/evaluations/runs/{run_id}"
    )

    assert detail_response.status_code == 200
    assert detail_response.json()["id"] == run_id
    assert len(detail_response.json()["results"]) == 2


def test_unknown_evaluation_run_returns_404(evaluation_client):
    response = evaluation_client.get(
        "/api/ai-studio/evaluations/runs/unknown-run-id"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Evaluation run not found."


def test_invalid_and_duplicate_models_are_rejected(
    evaluation_client,
    valid_evaluation_payload,
):
    invalid_payload = {
        **valid_evaluation_payload,
        "model_ids": [
            "gemini-model-that-does-not-exist",
            "gemini-3.5-flash-lite",
        ],
    }

    invalid_response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=invalid_payload,
    )

    assert invalid_response.status_code == 422
    assert "unavailable" in str(
        invalid_response.json()["detail"]
    ).lower()

    duplicate_payload = {
        **valid_evaluation_payload,
        "model_ids": [
            "gemini-3.8-flash",
            "gemini-3.8-flash",
        ],
    }

    duplicate_response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=duplicate_payload,
    )

    assert duplicate_response.status_code == 422
    assert duplicate_response.json()["detail"] == (
        "Each model can only be selected once."
    )


def test_evaluation_without_required_phrases_has_no_score(
    evaluation_client,
    valid_evaluation_payload,
    monkeypatch,
):
    payload = {
        **valid_evaluation_payload,
        "test_cases": [
            {
                **valid_evaluation_payload["test_cases"][0],
                "required_phrases": [],
            }
        ],
    }

    async def mock_generate(**kwargs):
        return {
            "answer": "Python is a programming language.",
            "model_id": kwargs["model_id"],
            "generation_id": f"generation-{kwargs['model_id']}",
            "attempts": [],
        }

    monkeypatch.setattr(
        evaluations_api,
        "generate_playground_response",
        mock_generate,
    )
    monkeypatch.setattr(
        evaluations_api,
        "_persist_playground_attempts",
        lambda **kwargs: None,
    )

    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=payload,
    )

    assert response.status_code == 200

    run = response.json()

    assert run["status"] == "completed"
    assert len(run["results"]) == 2

    for result in run["results"]:
        assert result["status"] == "success"
        assert result["score"] is None
        assert result["passed"] is None
        assert result["matched_phrases"] == []
        assert result["missing_phrases"] == []


def test_result_storage_failure_does_not_duplicate_attempt_persistence(
    evaluation_client,
    valid_evaluation_payload,
    monkeypatch,
):
    persistence_calls = []

    async def mock_generate(**kwargs):
        return {
            "answer": "Python is a readable programming language.",
            "model_id": kwargs["model_id"],
            "generation_id": f"generation-{kwargs['model_id']}",
            "attempts": [
                {
                    "attempt_number": 1,
                    "model_id": kwargs["model_id"],
                    "status": "success",
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                    "duration_ms": 400,
                }
            ],
        }

    def mock_persist(**kwargs):
        persistence_calls.append(kwargs)

    def fail_result_storage(**kwargs):
        raise RuntimeError("Simulated result storage failure")

    monkeypatch.setattr(
        evaluations_api,
        "generate_playground_response",
        mock_generate,
    )
    monkeypatch.setattr(
        evaluations_api,
        "_persist_playground_attempts",
        mock_persist,
    )
    monkeypatch.setattr(
        evaluations_api,
        "record_evaluation_result",
        fail_result_storage,
    )

    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=valid_evaluation_payload,
    )

    assert response.status_code == 500
    assert len(persistence_calls) == 1
    assert all(
        item["source"] == "evaluation_lab"
        for item in persistence_calls
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "   "),
        ("model_ids", ["gemini-3.8-flash", "   "]),
        ("system_instruction", "   "),
    ],
)
def test_evaluation_run_rejects_blank_run_fields(
    evaluation_client,
    valid_evaluation_payload,
    field,
    value,
):
    payload = valid_evaluation_payload.copy()
    payload[field] = value

    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "   "),
        ("name", "   "),
        ("prompt", "   "),
        ("required_phrases", ["   "]),
        ("reference_answer", "   "),
    ],
)
def test_evaluation_run_rejects_blank_test_case_fields(
    evaluation_client,
    valid_evaluation_payload,
    field,
    value,
):
    payload = valid_evaluation_payload.copy()
    payload["test_cases"] = [
        {**valid_evaluation_payload["test_cases"][0], field: value}
    ]

    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("phrases", [
    ["accuracy", "accuracy"],
    ["accuracy", "Accuracy"],
    ["accuracy", " accuracy "],
])
def test_evaluation_run_rejects_duplicate_required_phrases(
    evaluation_client,
    valid_evaluation_payload,
    phrases,
):
    payload = {
        **valid_evaluation_payload,
        "test_cases": [
            {
                **valid_evaluation_payload["test_cases"][0],
                "required_phrases": phrases,
            }
        ],
    }
    response = evaluation_client.post(
        "/api/ai-studio/evaluations/runs",
        json=payload,
    )
    assert response.status_code == 422
    assert "unique" in str(response.json()["detail"]).lower()

def test_evaluation_request_trims_surrounding_whitespace():
    from app.api.ai_studio_evaluations import EvaluationRunRequest

    payload = {
        "name": "  Comparison run  ",
        "model_ids": [
            "  gemini-3.8-flash  ",
            "  gemini-3.5-flash-lite  ",
        ],
        "test_cases": [
            {
                "id": "  case-001  ",
                "name": "  Basic Python  ",
                "prompt": "  Explain Python.  ",
                "required_phrases": ["  programming language  "],
                "reference_answer": "  Python is a language.  ",
            }
        ],
        "system_instruction": "  Be concise.  ",
    }

    request = EvaluationRunRequest.model_validate(payload)

    assert request.name == "Comparison run"
    assert request.model_ids == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert request.test_cases[0].id == "case-001"
    assert request.test_cases[0].name == "Basic Python"
    assert request.test_cases[0].prompt == "Explain Python."
    assert request.test_cases[0].required_phrases == [
        "programming language"
    ]
    assert request.test_cases[0].reference_answer == "Python is a language."
    assert request.system_instruction == "Be concise."

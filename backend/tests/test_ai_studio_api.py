import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api import ai as ai_api
from app.services.llm_service import PRIMARY_MODEL


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_playground_generates_response_with_custom_settings(
    client,
    monkeypatch,
):
    received = {}

    async def mock_generate_playground_response(**kwargs):
        received.update(kwargs)
        return {
            "answer": "Generated Playground response.",
            "model_id": PRIMARY_MODEL,
            "provider": "Gemini",
            "strategy": "selected",
        }

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain retrieval augmented generation.",
            "system_instruction": "You are an AI research assistant.",
            "temperature": 0.7,
            "max_output_tokens": 3000,
            "model_id": PRIMARY_MODEL,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "Generated Playground response."
    assert data["model_id"] == PRIMARY_MODEL
    assert data["provider"] == "Gemini"
    assert data["strategy"] == "selected"

    assert received == {
        "prompt": "Explain retrieval augmented generation.",
        "system_instruction": "You are an AI research assistant.",
        "temperature": 0.7,
        "max_output_tokens": 3000,
        "model_id": PRIMARY_MODEL,
    }


def test_playground_uses_default_settings(
    client,
    monkeypatch,
):
    received = {}

    async def mock_generate_playground_response(**kwargs):
        received.update(kwargs)
        return {
            "answer": "Default settings response.",
            "model_id": PRIMARY_MODEL,
            "provider": "Gemini",
            "strategy": "automatic_fallback",
        }

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain machine learning.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_id"] == PRIMARY_MODEL
    assert data["strategy"] == "automatic_fallback"

    assert received == {
        "prompt": "Explain machine learning.",
        "system_instruction": None,
        "temperature": 0.2,
        "max_output_tokens": 2048,
        "model_id": None,
    }


def test_playground_rejects_unknown_model_before_generation(
    client,
    monkeypatch,
):
    called = False

    async def mock_generate_playground_response(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("Generation should not be called.")

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain AI agents.",
            "model_id": "not-a-configured-model",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "The selected model is not available."
    )
    assert called is False


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "Test", "temperature": -0.1},
        {"prompt": "Test", "temperature": 2.1},
        {"prompt": "Test", "max_output_tokens": 0},
        {"prompt": "Test", "max_output_tokens": 8193},
        {"prompt": "Test", "model_id": ""},
    ],
)
def test_playground_rejects_invalid_input(
    client,
    payload,
):
    response = client.post(
        "/api/ai/playground",
        json=payload,
    )

    assert response.status_code == 422


def test_playground_returns_service_unavailable_on_configuration_error(
    client,
    monkeypatch,
):
    async def mock_generate_playground_response(**kwargs):
        raise ValueError("Missing API key.")

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain AI agents.",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI service configuration is incomplete."
    )


def test_playground_returns_service_unavailable_on_provider_error(
    client,
    monkeypatch,
):
    async def mock_generate_playground_response(**kwargs):
        raise RuntimeError("Provider unavailable.")

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain AI agents.",
            "model_id": PRIMARY_MODEL,
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI providers are currently unavailable. "
        "Please try again shortly."
    )

def test_playground_persists_successful_generation(
    client,
    monkeypatch,
):
    received = {}

    async def mock_generate_playground_response(**kwargs):
        return {
            "answer": "RAG retrieves relevant context.",
            "model_id": PRIMARY_MODEL,
            "provider": "Gemini",
            "strategy": "selected",
            "generation_id": "generation-api-test",
            "attempts": [
                {
                    "model_id": PRIMARY_MODEL,
                    "attempt_number": 1,
                    "status": "success",
                    "input_tokens": 120,
                    "output_tokens": 80,
                    "total_tokens": 200,
                    "duration_ms": 1250.5,
                    "error_category": None,
                }
            ],
        }

    def mock_create_conversation(**kwargs):
        received.update(kwargs)
        return {
            "id": "test-conversation-123",
        }

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )
    monkeypatch.setattr(
        ai_api,
        "create_conversation",
        mock_create_conversation,
    )

    persisted_attempts = []

    def mock_record_model_attempt(**kwargs):
        persisted_attempts.append(kwargs)

    monkeypatch.setattr(
        ai_api,
        "record_model_attempt",
        mock_record_model_attempt,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain RAG.",
            "system_instruction": "Be concise.",
            "temperature": 0.6,
            "max_output_tokens": 1500,
            "model_id": PRIMARY_MODEL,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "RAG retrieves relevant context."
    assert data["conversation_id"] == "test-conversation-123"

    assert received == {
        "prompt": "Explain RAG.",
        "answer": "RAG retrieves relevant context.",
        "model_id": PRIMARY_MODEL,
        "provider": "Gemini",
        "strategy": "selected",
        "system_instruction": "Be concise.",
        "temperature": 0.6,
        "max_output_tokens": 1500,
    }

    assert persisted_attempts == [
        {
            "generation_id": "generation-api-test",
            "conversation_id": "test-conversation-123",
            "source": "playground",
            "model_id": PRIMARY_MODEL,
            "provider": "Gemini",
            "strategy": "selected",
            "attempt_number": 1,
            "status": "success",
            "input_tokens": 120,
            "output_tokens": 80,
            "total_tokens": 200,
            "duration_ms": 1250.5,
            "estimated_cost_usd": None,
            "error_category": None,
        }
    ]


def test_playground_keeps_answer_when_persistence_fails(
    client,
    monkeypatch,
):
    async def mock_generate_playground_response(**kwargs):
        return {
            "answer": "Generated successfully.",
            "model_id": PRIMARY_MODEL,
            "provider": "Gemini",
            "strategy": "automatic_fallback",
        }

    def mock_create_conversation(**kwargs):
        raise RuntimeError("Database temporarily unavailable.")

    monkeypatch.setattr(
        ai_api,
        "generate_playground_response",
        mock_generate_playground_response,
    )
    monkeypatch.setattr(
        ai_api,
        "create_conversation",
        mock_create_conversation,
    )

    persisted_attempts = []

    def mock_record_model_attempt(**kwargs):
        persisted_attempts.append(kwargs)

    monkeypatch.setattr(
        ai_api,
        "record_model_attempt",
        mock_record_model_attempt,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain AI agents.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "Generated successfully."
    assert data["model_id"] == PRIMARY_MODEL
    assert data["conversation_id"] is None
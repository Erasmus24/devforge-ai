import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api import ai as ai_api


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_playground_generates_response_with_custom_settings(
    client,
    monkeypatch,
):
    received = {}

    async def mock_generate_ai_response(**kwargs):
        received.update(kwargs)
        return "Generated Playground response."

    monkeypatch.setattr(
        ai_api,
        "generate_ai_response",
        mock_generate_ai_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain retrieval augmented generation.",
            "system_instruction": "You are an AI research assistant.",
            "temperature": 0.7,
            "max_output_tokens": 3000,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "Generated Playground response."
    assert data["provider"] == "Gemini"
    assert data["strategy"] == "automatic_fallback"

    assert received == {
        "prompt": "Explain retrieval augmented generation.",
        "system_instruction": "You are an AI research assistant.",
        "temperature": 0.7,
        "max_output_tokens": 3000,
    }


def test_playground_uses_default_settings(
    client,
    monkeypatch,
):
    received = {}

    async def mock_generate_ai_response(**kwargs):
        received.update(kwargs)
        return "Default settings response."

    monkeypatch.setattr(
        ai_api,
        "generate_ai_response",
        mock_generate_ai_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain machine learning.",
        },
    )

    assert response.status_code == 200

    assert received == {
        "prompt": "Explain machine learning.",
        "system_instruction": None,
        "temperature": 0.2,
        "max_output_tokens": 2048,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "Test", "temperature": -0.1},
        {"prompt": "Test", "temperature": 2.1},
        {"prompt": "Test", "max_output_tokens": 0},
        {"prompt": "Test", "max_output_tokens": 8193},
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
    async def mock_generate_ai_response(**kwargs):
        raise ValueError("Missing API key.")

    monkeypatch.setattr(
        ai_api,
        "generate_ai_response",
        mock_generate_ai_response,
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
    async def mock_generate_ai_response(**kwargs):
        raise RuntimeError("Provider unavailable.")

    monkeypatch.setattr(
        ai_api,
        "generate_ai_response",
        mock_generate_ai_response,
    )

    response = client.post(
        "/api/ai/playground",
        json={
            "prompt": "Explain AI agents.",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI providers are currently unavailable. "
        "Please try again shortly."
    )
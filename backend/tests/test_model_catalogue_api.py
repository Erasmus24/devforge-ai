import pytest

from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_model_catalogue_returns_successful_response(client):
    response = client.get("/api/models")

    assert response.status_code == 200

    data = response.json()

    assert data["provider"] == "Google Gemini"
    assert data["total"] == 3
    assert data["selection_enabled"] is False


def test_model_catalogue_contains_configured_models(client):
    response = client.get("/api/models")

    models = response.json()["models"]

    assert len(models) == 3

    assert [
        model["id"] for model in models
    ] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


def test_model_catalogue_exposes_fallback_roles(client):
    response = client.get("/api/models")

    models = response.json()["models"]

    assert [
        model["role"] for model in models
    ] == [
        "primary",
        "fallback",
        "secondary_fallback",
    ]


def test_catalogue_models_have_expected_metadata(client):
    response = client.get("/api/models")

    models = response.json()["models"]

    for model in models:
        assert model["provider"] == "Google Gemini"
        assert model["configured"] is True
        assert model["selectable"] is False
        assert "text_generation" in model["capabilities"]

        assert model["context_window"] is None
        assert model["supports_vision"] is None
        assert model["supports_tools"] is None


def test_catalogue_models_have_configuration_sources(client):
    response = client.get("/api/models")

    models = response.json()["models"]

    for model in models:
        assert model["configuration_source"] in [
            "environment",
            "default",
        ]

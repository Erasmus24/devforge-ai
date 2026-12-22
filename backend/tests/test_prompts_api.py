import sqlite3

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.services import prompt_store


@pytest.fixture
def isolated_prompt_database(tmp_path, monkeypatch):
    """Use a separate SQLite database for every test."""

    database_path = tmp_path / "test_prompts.db"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        prompt_store,
        "get_database_connection",
        get_test_connection,
    )


@pytest.fixture
def client(isolated_prompt_database):
    with TestClient(app) as test_client:
        yield test_client


def sample_prompt_payload():
    return {
        "name": "Explain a technical concept",
        "description": "A reusable educational prompt.",
        "category": "research",
        "system_instruction": "You are a clear technical educator.",
        "template": "Explain {{topic}} for a {{audience}} audience.",
        "variables": [
            {
                "name": "topic",
                "description": "The subject to explain.",
                "default_value": "retrieval augmented generation",
                "required": True,
            },
            {
                "name": "audience",
                "description": "The intended audience.",
                "default_value": "beginner",
                "required": True,
            },
        ],
    }


def test_create_and_retrieve_prompt(client):
    response = client.post(
        "/api/prompts",
        json=sample_prompt_payload(),
    )

    assert response.status_code == 201

    created = response.json()

    assert created["name"] == "Explain a technical concept"
    assert created["category"] == "research"
    assert created["system_instruction"] == (
        "You are a clear technical educator."
    )
    assert len(created["variables"]) == 2
    assert created["id"]
    assert created["created_at"]
    assert created["updated_at"]

    retrieval = client.get(
        f"/api/prompts/{created['id']}"
    )

    assert retrieval.status_code == 200
    assert retrieval.json()["id"] == created["id"]
    assert retrieval.json()["template"] == (
        "Explain {{topic}} for a {{audience}} audience."
    )


def test_create_prompt_uses_default_values(client):
    response = client.post(
        "/api/prompts",
        json={
            "name": "Simple prompt",
            "template": "Explain artificial intelligence.",
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["category"] == "general"
    assert data["description"] == ""
    assert data["system_instruction"] is None
    assert data["variables"] == []


def test_list_prompts_with_search_category_and_pagination(client):
    first = sample_prompt_payload()

    second = {
        "name": "Generate Python tests",
        "description": "Create tests for Python code.",
        "category": "coding",
        "template": "Write tests for {{code}}.",
        "variables": [
            {
                "name": "code",
                "description": "Source code to test.",
            }
        ],
    }

    third = {
        "name": "Research assistant",
        "category": "research",
        "template": "Research {{subject}}.",
        "variables": [
            {
                "name": "subject",
                "description": "Research topic.",
            }
        ],
    }

    for payload in [first, second, third]:
        response = client.post("/api/prompts", json=payload)
        assert response.status_code == 201

    listing = client.get("/api/prompts")

    assert listing.status_code == 200
    assert listing.json()["total"] == 3
    assert len(listing.json()["prompts"]) == 3

    filtered = client.get(
        "/api/prompts",
        params={"category": "research"},
    )

    assert filtered.status_code == 200
    assert filtered.json()["total"] == 2
    assert all(
        prompt["category"] == "research"
        for prompt in filtered.json()["prompts"]
    )

    searched = client.get(
        "/api/prompts",
        params={"search": "Python"},
    )

    assert searched.status_code == 200
    assert searched.json()["total"] == 1
    assert searched.json()["prompts"][0]["name"] == (
        "Generate Python tests"
    )

    paginated = client.get(
        "/api/prompts",
        params={"limit": 1, "offset": 1},
    )

    assert paginated.status_code == 200
    assert paginated.json()["total"] == 3
    assert paginated.json()["limit"] == 1
    assert paginated.json()["offset"] == 1
    assert len(paginated.json()["prompts"]) == 1


def test_update_prompt(client):
    created = client.post(
        "/api/prompts",
        json=sample_prompt_payload(),
    )

    prompt_id = created.json()["id"]

    updated_payload = {
        "name": "Updated technical explainer",
        "description": "Updated description.",
        "category": "education",
        "system_instruction": "Use concise explanations.",
        "template": "Teach {{topic}}.",
        "variables": [
            {
                "name": "topic",
                "description": "The topic to teach.",
            }
        ],
    }

    response = client.put(
        f"/api/prompts/{prompt_id}",
        json=updated_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == prompt_id
    assert data["name"] == "Updated technical explainer"
    assert data["category"] == "education"
    assert data["template"] == "Teach {{topic}}."


def test_delete_prompt(client):
    created = client.post(
        "/api/prompts",
        json=sample_prompt_payload(),
    )

    prompt_id = created.json()["id"]

    response = client.delete(
        f"/api/prompts/{prompt_id}"
    )

    assert response.status_code == 200
    assert response.json() == {
        "prompt_id": prompt_id,
        "status": "deleted",
    }

    retrieval = client.get(
        f"/api/prompts/{prompt_id}"
    )

    assert retrieval.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {
            "name": "",
            "template": "Explain AI.",
        },
        {
            "name": "Missing variable",
            "template": "Explain {{topic}}.",
            "variables": [],
        },
        {
            "name": "Unused variable",
            "template": "Explain AI.",
            "variables": [
                {"name": "topic"}
            ],
        },
        {
            "name": "Duplicate variables",
            "template": "Explain {{topic}}.",
            "variables": [
                {"name": "topic"},
                {"name": "topic"},
            ],
        },
        {
            "name": "Invalid variable name",
            "template": "Explain {{topic}}.",
            "variables": [
                {"name": "123topic"}
            ],
        },
    ],
)
def test_create_prompt_rejects_invalid_input(client, payload):
    response = client.post(
        "/api/prompts",
        json=payload,
    )

    assert response.status_code == 422


def test_update_missing_prompt_returns_404(client):
    response = client.put(
        "/api/prompts/non-existent",
        json=sample_prompt_payload(),
    )

    assert response.status_code == 404


def test_get_missing_prompt_returns_404(client):
    response = client.get(
        "/api/prompts/non-existent"
    )

    assert response.status_code == 404


def test_delete_missing_prompt_returns_404(client):
    response = client.delete(
        "/api/prompts/non-existent"
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_list_prompts_rejects_invalid_pagination(client, params):
    response = client.get(
        "/api/prompts",
        params=params,
    )

    assert response.status_code == 422

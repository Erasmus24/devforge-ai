import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import conversation_store


@pytest.fixture
def isolated_conversation_database(tmp_path, monkeypatch):
    """Give every API test its own SQLite database."""

    database_path = tmp_path / "test_conversations_api.db"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        conversation_store,
        "get_database_connection",
        get_test_connection,
    )

    conversation_store.initialize_conversation_database()

    return database_path


@pytest.fixture
def client(isolated_conversation_database):
    with TestClient(app) as test_client:
        yield test_client


def create_sample_conversation(
    prompt="Explain Python programming.",
    answer="Python is a programming language.",
    model_id="gemini-3.8-flash",
):
    return conversation_store.create_conversation(
        prompt=prompt,
        answer=answer,
        model_id=model_id,
        provider="Gemini",
        strategy="automatic_fallback",
        system_instruction="Be clear and concise.",
        temperature=0.4,
        max_output_tokens=2048,
    )


def test_list_conversations_returns_summaries_and_pagination(client):
    create_sample_conversation(
        prompt="Explain Python.",
        answer="Python is a programming language.",
    )
    create_sample_conversation(
        prompt="Explain databases.",
        answer="Databases store structured information.",
    )
    create_sample_conversation(
        prompt="Explain cloud computing.",
        answer="Cloud computing provides remote resources.",
    )

    response = client.get(
        "/api/conversations",
        params={"limit": 2, "offset": 0},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 3
    assert data["limit"] == 2
    assert data["offset"] == 0
    assert len(data["conversations"]) == 2

    summary = data["conversations"][0]

    assert summary["id"]
    assert summary["title"]
    assert summary["created_at"]
    assert summary["updated_at"]
    assert summary["message_count"] == 2


def test_search_conversations_matches_titles_and_message_content(client):
    python_conversation = create_sample_conversation(
        prompt="Explain Python programming.",
        answer="Python supports automation and web development.",
    )

    create_sample_conversation(
        prompt="Explain database indexing.",
        answer="Indexes improve query performance.",
    )

    title_search = client.get(
        "/api/conversations",
        params={"search": "database"},
    )

    assert title_search.status_code == 200
    assert title_search.json()["total"] == 1
    assert title_search.json()["conversations"][0]["title"] == (
        "Explain database indexing."
    )

    content_search = client.get(
        "/api/conversations",
        params={"search": "automation"},
    )

    assert content_search.status_code == 200
    assert content_search.json()["total"] == 1
    assert content_search.json()["conversations"][0]["id"] == (
        python_conversation["id"]
    )


def test_get_conversation_returns_messages_and_generation_settings(client):
    created = create_sample_conversation(
        prompt="Explain retrieval augmented generation.",
        answer="RAG combines retrieval with language generation.",
        model_id="gemini-3.5-flash-lite",
    )

    response = client.get(
        f"/api/conversations/{created['id']}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == created["id"]
    assert data["title"] == (
        "Explain retrieval augmented generation."
    )
    assert len(data["messages"]) == 2

    user_message, assistant_message = data["messages"]

    assert user_message["role"] == "user"
    assert user_message["content"] == (
        "Explain retrieval augmented generation."
    )

    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"] == (
        "RAG combines retrieval with language generation."
    )
    assert assistant_message["model_id"] == (
        "gemini-3.5-flash-lite"
    )
    assert assistant_message["provider"] == "Gemini"
    assert assistant_message["strategy"] == "automatic_fallback"
    assert assistant_message["system_instruction"] == (
        "Be clear and concise."
    )
    assert assistant_message["temperature"] == 0.4
    assert assistant_message["max_output_tokens"] == 2048


def test_get_missing_conversation_returns_404(client):
    response = client.get(
        "/api/conversations/missing-conversation"
    )

    assert response.status_code == 404


def test_delete_conversation_removes_it_and_its_messages(client):
    created = create_sample_conversation()

    response = client.delete(
        f"/api/conversations/{created['id']}"
    )

    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": created["id"],
        "status": "deleted",
    }

    retrieval = client.get(
        f"/api/conversations/{created['id']}"
    )

    assert retrieval.status_code == 404

    listing = client.get("/api/conversations")

    assert listing.status_code == 200
    assert listing.json()["total"] == 0


def test_delete_missing_conversation_returns_404(client):
    response = client.delete(
        "/api/conversations/missing-conversation"
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
        {"search": "x" * 201},
    ],
)
def test_list_conversations_rejects_invalid_query_parameters(
    client,
    params,
):
    response = client.get(
        "/api/conversations",
        params=params,
    )

    assert response.status_code == 422
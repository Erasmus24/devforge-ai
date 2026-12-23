import sqlite3

import pytest

from app.services import conversation_store

@pytest.fixture
def isolated_conversation_database(tmp_path, monkeypatch):
    """Give every test its own SQLite database."""

    database_path = tmp_path / "test_conversations.db"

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

def test_create_conversation_stores_initial_exchange(
    isolated_conversation_database,
):
    conversation = conversation_store.create_conversation(
        prompt="Explain retrieval augmented generation.",
        answer="RAG combines retrieval with generation.",
        model_id="gemini-3.5-flash-lite",
        provider="Gemini",
        strategy="selected",
        system_instruction="Be concise.",
        temperature=0.4,
        max_output_tokens=1024,
    )

    assert conversation["id"]
    assert conversation["title"] == (
        "Explain retrieval augmented generation."
    )
    assert len(conversation["messages"]) == 2

    user_message, assistant_message = conversation["messages"]

    assert user_message["role"] == "user"
    assert user_message["content"] == (
        "Explain retrieval augmented generation."
    )
    assert user_message["temperature"] == 0.4
    assert user_message["max_output_tokens"] == 1024

    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"] == (
        "RAG combines retrieval with generation."
    )
    assert assistant_message["model_id"] == "gemini-3.5-flash-lite"
    assert assistant_message["provider"] == "Gemini"
    assert assistant_message["strategy"] == "selected"
    assert assistant_message["system_instruction"] == "Be concise."

def test_create_conversation_generates_a_safe_title(
    isolated_conversation_database,
):
    conversation = conversation_store.create_conversation(
        prompt="  Explain AI\nagents and workflows.  ",
        answer="AI agents can execute tasks.",
        model_id="gemini-3.8-flash",
    )

    assert conversation["title"] == (
        "Explain AI agents and workflows."
    )

def test_add_exchange_appends_messages_to_existing_conversation(
    isolated_conversation_database,
):
    created = conversation_store.create_conversation(
        prompt="What is Python?",
        answer="Python is a programming language.",
        model_id="gemini-3.8-flash",
    )

    updated = conversation_store.add_conversation_exchange(
        conversation_id=created["id"],
        prompt="What is it commonly used for?",
        answer="It is used for web development and automation.",
        model_id="gemini-3.5-flash-lite",
        strategy="selected",
        temperature=0.7,
        max_output_tokens=4096,
    )

    assert updated is not None
    assert len(updated["messages"]) == 4

    assert [
        message["role"]
        for message in updated["messages"]
    ] == ["user", "assistant", "user", "assistant"]

    final_answer = updated["messages"][-1]

    assert final_answer["model_id"] == "gemini-3.5-flash-lite"
    assert final_answer["strategy"] == "selected"
    assert final_answer["temperature"] == 0.7
    assert final_answer["max_output_tokens"] == 4096

def test_add_exchange_returns_none_for_missing_conversation(
    isolated_conversation_database,
):
    result = conversation_store.add_conversation_exchange(
        conversation_id="missing-conversation",
        prompt="Hello",
        answer="Hi",
        model_id="gemini-3.8-flash",
    )

    assert result is None

def test_get_conversation_returns_none_for_missing_id(
    isolated_conversation_database,
):
    assert conversation_store.get_conversation(
        "missing-conversation"
    ) is None

def test_search_and_paginate_conversations(
    isolated_conversation_database,
):
    first = conversation_store.create_conversation(
        prompt="Explain Python programming.",
        answer="Python is a programming language.",
        model_id="gemini-3.8-flash",
    )

    conversation_store.create_conversation(
        prompt="Explain database indexing.",
        answer="Indexes improve database query performance.",
        model_id="gemini-3.8-flash",
    )

    conversation_store.create_conversation(
        prompt="Explain cloud computing.",
        answer="Cloud computing provides remote resources.",
        model_id="gemini-3.8-flash",
    )

    all_conversations = conversation_store.list_conversations()

    assert all_conversations["total"] == 3
    assert len(all_conversations["conversations"]) == 3

    searched = conversation_store.list_conversations(
        search="database",
    )

    assert searched["total"] == 1
    assert searched["conversations"][0]["title"] == (
        "Explain database indexing."
    )

    searched_by_answer = conversation_store.list_conversations(
        search="programming language",
    )

    assert searched_by_answer["total"] == 1
    assert searched_by_answer["conversations"][0]["id"] == first["id"]

    paginated = conversation_store.list_conversations(
        limit=1,
        offset=1,
    )

    assert paginated["total"] == 3
    assert paginated["limit"] == 1
    assert paginated["offset"] == 1
    assert len(paginated["conversations"]) == 1

def test_delete_conversation_also_deletes_messages(
    isolated_conversation_database,
):
    conversation = conversation_store.create_conversation(
        prompt="Explain SQLite.",
        answer="SQLite is an embedded database.",
        model_id="gemini-3.8-flash",
    )

    assert conversation_store.delete_conversation(
        conversation["id"]
    ) is True

    assert conversation_store.get_conversation(
        conversation["id"]
    ) is None

    connection = sqlite3.connect(
        isolated_conversation_database
    )

    try:
        message_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM playground_messages
            WHERE conversation_id = ?
            """,
            (conversation["id"],),
        ).fetchone()[0]
    finally:
        connection.close()

    assert message_count == 0

def test_delete_missing_conversation_returns_false(
    isolated_conversation_database,
):
    assert conversation_store.delete_conversation(
        "missing-conversation"
    ) is False
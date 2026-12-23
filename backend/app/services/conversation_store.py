import uuid
from datetime import datetime, timezone
from typing import Any

from app.services.execution_store import get_database_connection


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_conversation_database() -> None:
    """Create persistent Playground conversation tables."""

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS playground_conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS playground_messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                model_id TEXT,
                provider TEXT,
                strategy TEXT,
                system_instruction TEXT,
                temperature REAL,
                max_output_tokens INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES playground_conversations(id)
                    ON DELETE CASCADE
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_playground_conversations_updated
            ON playground_conversations(updated_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_playground_messages_conversation
            ON playground_messages(conversation_id, created_at)
            """
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def _serialize_message(row: Any) -> dict[str, Any]:
    return dict(row)


def _serialize_conversation(row: Any) -> dict[str, Any]:
    return dict(row)


def create_conversation(
    prompt: str,
    answer: str,
    model_id: str,
    provider: str = "Gemini",
    strategy: str = "automatic_fallback",
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
) -> dict[str, Any]:
    """Create a conversation containing its initial user and assistant messages."""

    conversation_id = str(uuid.uuid4())
    now = _now()
    title = prompt.strip().replace("\r", " ").replace("\n", " ")[:100]

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute(
            """
            INSERT INTO playground_conversations (
                id, title, created_at, updated_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, title or "New conversation", now, now),
        )

        connection.executemany(
            """
            INSERT INTO playground_messages (
                id,
                conversation_id,
                role,
                content,
                model_id,
                provider,
                strategy,
                system_instruction,
                temperature,
                max_output_tokens,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(uuid.uuid4()),
                    conversation_id,
                    "user",
                    prompt,
                    None,
                    None,
                    None,
                    system_instruction,
                    temperature,
                    max_output_tokens,
                    now,
                ),
                (
                    str(uuid.uuid4()),
                    conversation_id,
                    "assistant",
                    answer,
                    model_id,
                    provider,
                    strategy,
                    system_instruction,
                    temperature,
                    max_output_tokens,
                    now,
                ),
            ],
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise RuntimeError("The conversation could not be retrieved after creation.")

    return conversation


def add_conversation_exchange(
    conversation_id: str,
    prompt: str,
    answer: str,
    model_id: str,
    provider: str = "Gemini",
    strategy: str = "automatic_fallback",
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
) -> dict[str, Any] | None:
    """Append a user and assistant exchange to an existing conversation."""

    now = _now()
    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        existing = connection.execute(
            """
            SELECT id
            FROM playground_conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()

        if existing is None:
            return None

        connection.executemany(
            """
            INSERT INTO playground_messages (
                id,
                conversation_id,
                role,
                content,
                model_id,
                provider,
                strategy,
                system_instruction,
                temperature,
                max_output_tokens,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    str(uuid.uuid4()),
                    conversation_id,
                    "user",
                    prompt,
                    None,
                    None,
                    None,
                    system_instruction,
                    temperature,
                    max_output_tokens,
                    now,
                ),
                (
                    str(uuid.uuid4()),
                    conversation_id,
                    "assistant",
                    answer,
                    model_id,
                    provider,
                    strategy,
                    system_instruction,
                    temperature,
                    max_output_tokens,
                    now,
                ),
            ],
        )

        connection.execute(
            """
            UPDATE playground_conversations
            SET updated_at = ?
            WHERE id = ?
            """,
            (now, conversation_id),
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return get_conversation(conversation_id)


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    """Retrieve a conversation and its messages."""

    connection = get_database_connection()

    try:
        conversation = connection.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM playground_conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()

        if conversation is None:
            return None

        messages = connection.execute(
            """
            SELECT
                id,
                conversation_id,
                role,
                content,
                model_id,
                provider,
                strategy,
                system_instruction,
                temperature,
                max_output_tokens,
                created_at
            FROM playground_messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (conversation_id,),
        ).fetchall()

        result = _serialize_conversation(conversation)
        result["messages"] = [
            _serialize_message(message)
            for message in messages
        ]

        return result

    finally:
        connection.close()


def list_conversations(
    search: str = "",
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """Search and paginate conversations, newest activity first."""

    connection = get_database_connection()

    try:
        search_term = f"%{search.strip()}%"

        total = connection.execute(
            """
            SELECT COUNT(*)
            FROM playground_conversations
            WHERE title LIKE ?
               OR id IN (
                    SELECT conversation_id
                    FROM playground_messages
                    WHERE content LIKE ?
               )
            """,
            (search_term, search_term),
        ).fetchone()[0]

        rows = connection.execute(
            """
            SELECT DISTINCT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                (
                    SELECT COUNT(*)
                    FROM playground_messages m
                    WHERE m.conversation_id = c.id
                ) AS message_count
            FROM playground_conversations c
            WHERE c.title LIKE ?
               OR c.id IN (
                    SELECT conversation_id
                    FROM playground_messages
                    WHERE content LIKE ?
               )
            ORDER BY c.updated_at DESC
            LIMIT ? OFFSET ?
            """,
            (search_term, search_term, limit, offset),
        ).fetchall()

        return {
            "conversations": [
                dict(row)
                for row in rows
            ],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    finally:
        connection.close()


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation and its messages."""

    connection = get_database_connection()

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        cursor = connection.execute(
            """
            DELETE FROM playground_conversations
            WHERE id = ?
            """,
            (conversation_id,),
        )

        connection.commit()
        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
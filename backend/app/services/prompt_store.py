import json

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.services.execution_store import get_database_connection


def initialize_prompt_database():
    """Create persistent prompt library storage."""

    connection = get_database_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prompts (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'general',
                system_instruction TEXT,
                template TEXT NOT NULL,
                variables_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_prompts_updated_at
            ON prompts(updated_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_prompts_category
            ON prompts(category)
        """)

        connection.commit()

    finally:
        connection.close()


def _serialize_prompt(row) -> dict[str, Any]:
    """Convert a SQLite prompt record into an API-friendly dictionary."""

    prompt = dict(row)
    prompt["variables"] = json.loads(prompt.pop("variables_json"))

    return prompt


def create_prompt(
    name: str,
    description: str,
    category: str,
    system_instruction: str | None,
    template: str,
    variables: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create and persist a prompt."""

    prompt_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO prompts (
                id,
                name,
                description,
                category,
                system_instruction,
                template,
                variables_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prompt_id,
                name,
                description,
                category,
                system_instruction,
                template,
                json.dumps(variables),
                now,
                now,
            ),
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return get_prompt(prompt_id)


def get_prompt(prompt_id: str) -> dict[str, Any] | None:
    """Retrieve one prompt by ID."""

    connection = get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM prompts
            WHERE id = ?
            """,
            (prompt_id,),
        ).fetchone()

        return _serialize_prompt(row) if row else None

    finally:
        connection.close()


def list_prompts(
    search: str = "",
    category: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Search and retrieve prompts with pagination."""

    conditions = []
    parameters: list[Any] = []

    if search:
        conditions.append("""
            (
                name LIKE ?
                OR description LIKE ?
                OR template LIKE ?
            )
        """)

        search_term = f"%{search}%"
        parameters.extend([search_term, search_term, search_term])

    if category:
        conditions.append("category = ?")
        parameters.append(category)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    connection = get_database_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            f"SELECT COUNT(*) AS total FROM prompts {where_clause}",
            parameters,
        )

        total = cursor.fetchone()["total"]

        cursor.execute(
            f"""
            SELECT *
            FROM prompts
            {where_clause}
            ORDER BY updated_at DESC
            LIMIT ? OFFSET ?
            """,
            (*parameters, limit, offset),
        )

        prompts = [
            _serialize_prompt(row)
            for row in cursor.fetchall()
        ]

        return {
            "prompts": prompts,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    finally:
        connection.close()


def update_prompt(
    prompt_id: str,
    name: str,
    description: str,
    category: str,
    system_instruction: str | None,
    template: str,
    variables: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Update an existing prompt."""

    now = datetime.now(timezone.utc).isoformat()

    connection = get_database_connection()

    try:
        cursor = connection.execute(
            """
            UPDATE prompts
            SET
                name = ?,
                description = ?,
                category = ?,
                system_instruction = ?,
                template = ?,
                variables_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                name,
                description,
                category,
                system_instruction,
                template,
                json.dumps(variables),
                now,
                prompt_id,
            ),
        )

        connection.commit()

        if cursor.rowcount == 0:
            return None

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return get_prompt(prompt_id)


def delete_prompt(prompt_id: str) -> bool:
    """Delete a prompt by ID."""

    connection = get_database_connection()

    try:
        cursor = connection.execute(
            """
            DELETE FROM prompts
            WHERE id = ?
            """,
            (prompt_id,),
        )

        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

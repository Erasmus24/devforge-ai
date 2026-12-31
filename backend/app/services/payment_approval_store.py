import json

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.services.execution_store import get_database_connection


def initialize_payment_approval_database():
    """Create persistent payment approval and decision-history tables."""

    connection = get_database_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS payment_approval_requests (
                id TEXT PRIMARY KEY,
                execution_id TEXT NOT NULL,
                payment_details_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS payment_approval_decisions (
                id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                decision TEXT NOT NULL
                    CHECK (decision IN ('approved', 'rejected')),
                reviewer_label TEXT NOT NULL,
                reviewer_identity_verified INTEGER NOT NULL DEFAULT 0
                    CHECK (reviewer_identity_verified IN (0, 1)),
                reason TEXT NOT NULL,
                decided_at TEXT NOT NULL,
                FOREIGN KEY (request_id)
                    REFERENCES payment_approval_requests(id)
                    ON DELETE RESTRICT
            )
        """)

        connection.execute("""
            CREATE TRIGGER IF NOT EXISTS
            prevent_payment_approval_decision_update
            BEFORE UPDATE ON payment_approval_decisions
            BEGIN
                SELECT RAISE(ABORT, 'Payment approval decisions are immutable.');
            END
        """)

        connection.execute("""
            CREATE TRIGGER IF NOT EXISTS
            prevent_payment_approval_decision_delete
            BEFORE DELETE ON payment_approval_decisions
            BEGIN
                SELECT RAISE(ABORT, 'Payment approval decisions are immutable.');
            END
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_payment_approval_requests_execution_id
            ON payment_approval_requests(execution_id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_payment_approval_requests_status
            ON payment_approval_requests(status)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_payment_approval_decisions_request_id
            ON payment_approval_decisions(request_id)
        """)

        connection.commit()

    finally:
        connection.close()


def create_payment_approval_request(
    execution_id: str,
    payment_details: dict[str, Any],
) -> dict[str, Any]:
    """Create a pending approval request for an existing workflow run."""

    if not isinstance(execution_id, str) or not execution_id.strip():
        raise ValueError("A valid workflow execution ID is required.")

    if not isinstance(payment_details, dict):
        raise ValueError("Payment details must be a dictionary.")

    request_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    details_json = json.dumps(payment_details, ensure_ascii=False)

    connection = get_database_connection()

    try:
        execution = connection.execute(
            """
            SELECT id
            FROM visual_workflow_runs
            WHERE id = ?
            """,
            (execution_id,),
        ).fetchone()

        if execution is None:
            raise ValueError("The referenced workflow execution does not exist.")

        connection.execute(
            """
            INSERT INTO payment_approval_requests (
                id,
                execution_id,
                payment_details_json,
                status,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, 'pending', ?, ?)
            """,
            (
                request_id,
                execution_id,
                details_json,
                now,
                now,
            ),
        )

        connection.commit()

    finally:
        connection.close()

    return get_payment_approval_request(request_id)


def get_payment_approval_request(
    request_id: str,
) -> dict[str, Any] | None:
    """Retrieve an approval request and its current status."""

    connection = get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM payment_approval_requests
            WHERE id = ?
            """,
            (request_id,),
        ).fetchone()

        if row is None:
            return None

        return {
            "request_id": row["id"],
            "execution_id": row["execution_id"],
            "payment_details": json.loads(row["payment_details_json"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    finally:
        connection.close()


def list_payment_approval_requests(
    status: str | None = None,
) -> list[dict[str, Any]]:
    """List approval requests, optionally filtered by status."""

    connection = get_database_connection()

    try:
        if status is None:
            rows = connection.execute(
                """
                SELECT *
                FROM payment_approval_requests
                ORDER BY created_at DESC
                """
            ).fetchall()
        else:
            if (
                not isinstance(status, str)
                or status not in {"pending", "approved", "rejected"}
            ):
                raise ValueError("Invalid payment approval status.")

            rows = connection.execute(
                """
                SELECT *
                FROM payment_approval_requests
                WHERE status = ?
                ORDER BY created_at DESC
                """,
                (status,),
            ).fetchall()

        return [
            {
                "request_id": row["id"],
                "execution_id": row["execution_id"],
                "payment_details": json.loads(row["payment_details_json"]),
                "status": row["status"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    finally:
        connection.close()


def record_payment_approval_decision(
    request_id: str,
    decision: str,
    reviewer_label: str,
    reason: str,
) -> dict[str, Any]:
    """Record one explicit decision for a pending request."""

    if (
        not isinstance(decision, str)
        or decision not in {"approved", "rejected"}
    ):
        raise ValueError("Decision must be approved or rejected.")

    if not isinstance(reviewer_label, str) or not reviewer_label.strip():
        raise ValueError("A reviewer label is required.")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A decision reason is required.")

    now = datetime.now(timezone.utc).isoformat()
    decision_id = str(uuid4())

    connection = get_database_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        request = connection.execute(
            """
            SELECT status
            FROM payment_approval_requests
            WHERE id = ?
            """,
            (request_id,),
        ).fetchone()

        if request is None:
            raise ValueError("Payment approval request was not found.")

        if request["status"] != "pending":
            raise ValueError(
                "Only pending payment approval requests can be decided."
            )

        cursor = connection.execute(
            """
            UPDATE payment_approval_requests
            SET status = ?, updated_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (decision, now, request_id),
        )

        if cursor.rowcount != 1:
            raise ValueError(
                "Payment approval request is no longer pending."
            )

        connection.execute(
            """
            INSERT INTO payment_approval_decisions (
                id,
                request_id,
                decision,
                reviewer_label,
                reviewer_identity_verified,
                reason,
                decided_at
            )
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (
                decision_id,
                request_id,
                decision,
                reviewer_label.strip(),
                reason.strip(),
                now,
            ),
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return get_payment_approval_request(request_id)


def get_payment_approval_decisions(
    request_id: str,
) -> list[dict[str, Any]]:
    """Retrieve the recorded decision history for a request."""

    connection = get_database_connection()

    try:
        rows = connection.execute(
            """
            SELECT
                id,
                request_id,
                decision,
                reviewer_label,
                reviewer_identity_verified,
                reason,
                decided_at
            FROM payment_approval_decisions
            WHERE request_id = ?
            ORDER BY decided_at ASC, id ASC
            """,
            (request_id,),
        ).fetchall()

        return [
            {
                "decision_id": row["id"],
                "request_id": row["request_id"],
                "decision": row["decision"],
                "reviewer_label": row["reviewer_label"],
                "reviewer_identity_verified": bool(
                    row["reviewer_identity_verified"]
                ),
                "reason": row["reason"],
                "decided_at": row["decided_at"],
            }
            for row in rows
        ]

    finally:
        connection.close()
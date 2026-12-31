import sqlite3

import pytest

from app.services import payment_approval_store as store


@pytest.fixture
def payment_database(tmp_path, monkeypatch):
    database_path = tmp_path / "payment-approval.db"

    def get_connection():
        connection = sqlite3.connect(str(database_path), timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(store, "get_database_connection", get_connection)

    connection = get_connection()
    try:
        connection.execute("""
            CREATE TABLE visual_workflow_runs (
                id TEXT PRIMARY KEY
            )
        """)
        connection.execute(
            "INSERT INTO visual_workflow_runs (id) VALUES (?)",
            ("execution-001",),
        )
        connection.commit()
    finally:
        connection.close()

    store.initialize_payment_approval_database()

    return database_path


def create_request():
    return store.create_payment_approval_request(
        "execution-001",
        {
            "amount": "125.00",
            "currency": "ZAR",
            "payee": "Test Supplier",
        },
    )


def test_initialize_creates_payment_approval_tables(payment_database):
    connection = sqlite3.connect(payment_database)
    try:
        tables = {
            row[0]
            for row in connection.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """).fetchall()
        }
    finally:
        connection.close()

    assert "payment_approval_requests" in tables
    assert "payment_approval_decisions" in tables


def test_initialize_is_safe_to_run_repeatedly(payment_database):
    store.initialize_payment_approval_database()
    store.initialize_payment_approval_database()

    request = create_request()

    assert request["status"] == "pending"


def test_initialize_creates_decision_immutability_triggers(payment_database):
    connection = sqlite3.connect(payment_database)
    try:
        triggers = {
            row[0]
            for row in connection.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'trigger'
            """).fetchall()
        }
    finally:
        connection.close()

    assert "prevent_payment_approval_decision_update" in triggers
    assert "prevent_payment_approval_decision_delete" in triggers


def test_create_request_starts_pending_and_preserves_payment_details(
    payment_database,
):
    details = {
        "amount": "125.00",
        "currency": "ZAR",
        "payee": "Test Supplier",
    }

    request = store.create_payment_approval_request(
        "execution-001",
        details,
    )

    assert request["request_id"]
    assert request["execution_id"] == "execution-001"
    assert request["payment_details"] == details
    assert request["status"] == "pending"
    assert request["created_at"]
    assert request["updated_at"]


def test_get_request_returns_none_for_unknown_id(payment_database):
    assert store.get_payment_approval_request("missing-request") is None


def test_create_request_rejects_empty_execution_id(payment_database):
    with pytest.raises(ValueError, match="execution ID"):
        store.create_payment_approval_request(
            " ",
            {"amount": "10.00"},
        )


def test_create_request_rejects_non_string_execution_id(payment_database):
    with pytest.raises(ValueError, match="execution ID"):
        store.create_payment_approval_request(
            None,
            {"amount": "10.00"},
        )


def test_create_request_rejects_non_dictionary_payment_details(
    payment_database,
):
    with pytest.raises(ValueError, match="dictionary"):
        store.create_payment_approval_request(
            "execution-001",
            ["not", "a", "dictionary"],
        )


def test_create_request_rejects_unknown_workflow_execution(payment_database):
    with pytest.raises(ValueError, match="does not exist"):
        store.create_payment_approval_request(
            "missing-execution",
            {"amount": "10.00"},
        )


def test_list_requests_returns_all_requests(payment_database):
    first = create_request()
    second = create_request()

    requests = store.list_payment_approval_requests()

    assert len(requests) == 2
    assert {item["request_id"] for item in requests} == {
        first["request_id"],
        second["request_id"],
    }


def test_list_requests_filters_by_status(payment_database):
    pending = create_request()

    approved = store.create_payment_approval_request(
        "execution-001",
        {"amount": "200.00"},
    )
    store.record_payment_approval_decision(
        approved["request_id"],
        "approved",
        "Reviewer One",
        "Approved for testing",
    )

    assert [
        item["request_id"]
        for item in store.list_payment_approval_requests("pending")
    ] == [pending["request_id"]]

    assert [
        item["request_id"]
        for item in store.list_payment_approval_requests("approved")
    ] == [approved["request_id"]]

    assert store.list_payment_approval_requests("rejected") == []


@pytest.mark.parametrize("status", ["unknown", [], {}])
def test_list_requests_rejects_invalid_status(payment_database, status):
    with pytest.raises(ValueError, match="Invalid"):
        store.list_payment_approval_requests(status)


def test_approval_decision_updates_request_and_records_history(
    payment_database,
):
    request = create_request()

    result = store.record_payment_approval_decision(
        request["request_id"],
        "approved",
        "Reviewer One",
        "Payment details verified",
    )

    assert result["status"] == "approved"

    history = store.get_payment_approval_decisions(request["request_id"])

    assert len(history) == 1
    assert history[0]["decision"] == "approved"
    assert history[0]["reviewer_label"] == "Reviewer One"
    assert history[0]["reason"] == "Payment details verified"
    assert history[0]["reviewer_identity_verified"] is False
    assert history[0]["decided_at"]


def test_rejection_decision_updates_request_and_records_history(
    payment_database,
):
    request = create_request()

    result = store.record_payment_approval_decision(
        request["request_id"],
        "rejected",
        "Reviewer Two",
        "Supporting documentation is incomplete",
    )

    assert result["status"] == "rejected"

    history = store.get_payment_approval_decisions(request["request_id"])

    assert len(history) == 1
    assert history[0]["decision"] == "rejected"
    assert history[0]["reason"] == (
        "Supporting documentation is incomplete"
    )


@pytest.mark.parametrize("decision", ["pending", "cancelled", "", None, [], {}])
def test_record_decision_rejects_invalid_decision(
    payment_database,
    decision,
):
    request = create_request()

    with pytest.raises(ValueError, match="Decision"):
        store.record_payment_approval_decision(
            request["request_id"],
            decision,
            "Reviewer",
            "Test reason",
        )


@pytest.mark.parametrize("reviewer_label", ["", " ", None, 123])
def test_record_decision_requires_reviewer_label(
    payment_database,
    reviewer_label,
):
    request = create_request()

    with pytest.raises(ValueError, match="reviewer label"):
        store.record_payment_approval_decision(
            request["request_id"],
            "approved",
            reviewer_label,
            "Test reason",
        )


@pytest.mark.parametrize("reason", ["", " ", None, 123])
def test_record_decision_requires_reason(payment_database, reason):
    request = create_request()

    with pytest.raises(ValueError, match="reason"):
        store.record_payment_approval_decision(
            request["request_id"],
            "approved",
            "Reviewer",
            reason,
        )


def test_record_decision_rejects_missing_request(payment_database):
    with pytest.raises(ValueError, match="not found"):
        store.record_payment_approval_decision(
            "missing-request",
            "approved",
            "Reviewer",
            "Test reason",
        )


def test_record_decision_rejects_second_decision(payment_database):
    request = create_request()

    store.record_payment_approval_decision(
        request["request_id"],
        "approved",
        "Reviewer One",
        "First decision",
    )

    with pytest.raises(ValueError, match="pending"):
        store.record_payment_approval_decision(
            request["request_id"],
            "rejected",
            "Reviewer Two",
            "Second decision",
        )

    history = store.get_payment_approval_decisions(request["request_id"])

    assert len(history) == 1
    assert history[0]["decision"] == "approved"
    assert history[0]["reason"] == "First decision"


def test_decision_history_cannot_be_updated_directly(payment_database):
    request = create_request()

    store.record_payment_approval_decision(
        request["request_id"],
        "approved",
        "Reviewer",
        "Original reason",
    )

    connection = sqlite3.connect(payment_database)
    try:
        with pytest.raises(
            sqlite3.IntegrityError,
            match="immutable",
        ):
            connection.execute("""
                UPDATE payment_approval_decisions
                SET reason = 'Tampered reason'
            """)
    finally:
        connection.close()

    history = store.get_payment_approval_decisions(request["request_id"])

    assert len(history) == 1
    assert history[0]["reason"] == "Original reason"


def test_decision_history_cannot_be_deleted_directly(payment_database):
    request = create_request()

    store.record_payment_approval_decision(
        request["request_id"],
        "rejected",
        "Reviewer",
        "Original rejection reason",
    )

    connection = sqlite3.connect(payment_database)
    try:
        with pytest.raises(
            sqlite3.IntegrityError,
            match="immutable",
        ):
            connection.execute("""
                DELETE FROM payment_approval_decisions
            """)
    finally:
        connection.close()

    history = store.get_payment_approval_decisions(request["request_id"])

    assert len(history) == 1
    assert history[0]["decision"] == "rejected"


def test_missing_request_has_no_decision_history(payment_database):
    assert store.get_payment_approval_decisions("missing-request") == []
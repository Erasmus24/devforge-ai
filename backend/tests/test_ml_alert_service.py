import pytest

from app.services import ml_deployment_service as deployments
from app.services import ml_alert_service as alerts


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    database_dir = tmp_path / "model_studio"
    database_path = database_dir / "deployments.db"

    monkeypatch.setattr(deployments, "DATABASE_DIR", database_dir)
    monkeypatch.setattr(deployments, "DATABASE_PATH", database_path)

    deployments.initialize_deployment_database()
    alerts.initialize_alert_database()

    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            INSERT INTO model_deployments (
                deployment_id, deployment_name, model_name,
                model_version, alias, status, error_message,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "deployment-test-001",
                "Test deployment",
                "devforge-model",
                "1",
                None,
                "ACTIVE",
                None,
                "2026-12-21T10:00:00+00:00",
                "2026-12-21T10:00:00+00:00",
            ),
        )
        connection.commit()
    finally:
        connection.close()


@pytest.fixture
def sample_alert():
    return {
        "code": "HIGH_FAILURE_RATE",
        "severity": "CRITICAL",
        "message": "Prediction failure rate exceeded the critical threshold.",
        "metric": "failure_rate_percent",
        "value": 12.5,
        "threshold": 10.0,
    }


def test_initialize_alert_database_is_idempotent():
    alerts.initialize_alert_database()
    alerts.initialize_alert_database()


def test_synchronize_alerts_creates_new_alert(sample_alert):
    result = alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    assert result["created"] == 1
    assert result["updated"] == 0
    assert result["resolved"] == 0
    assert result["active_count"] == 1

    records = alerts.list_alerts()

    assert len(records) == 1
    assert records[0]["code"] == "HIGH_FAILURE_RATE"
    assert records[0]["status"] == "OPEN"
    assert records[0]["severity"] == "CRITICAL"
    assert records[0]["value"] == 12.5
    assert records[0]["threshold"] == 10.0


def test_synchronize_alerts_updates_existing_condition_without_duplicates(
    sample_alert,
):
    first = alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    updated_alert = {
        **sample_alert,
        "value": 15.0,
        "message": "Prediction failure rate increased.",
    }

    second = alerts.synchronize_alerts(
        "deployment-test-001",
        [updated_alert],
        "2026-12-21T10:05:00+00:00",
    )

    records = alerts.list_alerts()

    assert first["created"] == 1
    assert second["created"] == 0
    assert second["updated"] == 1
    assert len(records) == 1
    assert records[0]["value"] == 15.0
    assert records[0]["message"] == "Prediction failure rate increased."
    assert records[0]["last_seen_at"] == "2026-12-21T10:05:00+00:00"


def test_acknowledged_alert_stays_acknowledged_when_condition_persists(
    sample_alert,
):
    created = alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    alert_id = alerts.list_alerts()[0]["alert_id"]
    acknowledged = alerts.acknowledge_alert(alert_id)

    assert acknowledged["status"] == "ACKNOWLEDGED"
    assert acknowledged["acknowledged_at"]

    alerts.synchronize_alerts(
        "deployment-test-001",
        [{**sample_alert, "value": 14.0}],
        "2026-12-21T10:05:00+00:00",
    )

    result = alerts.get_alert(alert_id)

    assert result["status"] == "ACKNOWLEDGED"
    assert result["value"] == 14.0
    assert result["acknowledged_at"] == acknowledged["acknowledged_at"]


def test_synchronize_alerts_resolves_condition_that_disappears(
    sample_alert,
):
    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    alert_id = alerts.list_alerts()[0]["alert_id"]

    result = alerts.synchronize_alerts(
        "deployment-test-001",
        [],
        "2026-12-21T10:05:00+00:00",
    )

    resolved = alerts.get_alert(alert_id)

    assert result["resolved"] == 1
    assert resolved["status"] == "RESOLVED"
    assert resolved["resolved_at"] == "2026-12-21T10:05:00+00:00"


def test_resolved_condition_creates_new_occurrence_when_it_returns(
    sample_alert,
):
    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    original_id = alerts.list_alerts()[0]["alert_id"]

    alerts.synchronize_alerts(
        "deployment-test-001",
        [],
        "2026-12-21T10:05:00+00:00",
    )

    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:10:00+00:00",
    )

    records = alerts.list_alerts(limit=10)

    assert len(records) == 2

    reopened = next(
        record for record in records
        if record["status"] == "OPEN"
    )
    resolved = next(
        record for record in records
        if record["status"] == "RESOLVED"
    )

    assert reopened["alert_id"] != original_id
    assert resolved["alert_id"] == original_id


def test_acknowledge_alert_returns_error_for_resolved_alert(sample_alert):
    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    alert_id = alerts.list_alerts()[0]["alert_id"]

    alerts.synchronize_alerts(
        "deployment-test-001",
        [],
        "2026-12-21T10:05:00+00:00",
    )

    with pytest.raises(ValueError, match="cannot be acknowledged"):
        alerts.acknowledge_alert(alert_id)


def test_acknowledge_alert_returns_error_for_unknown_id():
    with pytest.raises(ValueError, match="not found"):
        alerts.acknowledge_alert("unknown-alert")


def test_list_alerts_filters_by_status_and_severity(sample_alert):
    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )

    result = alerts.list_alerts(
        status="OPEN",
        severity="CRITICAL",
    )

    assert len(result) == 1
    assert result[0]["code"] == "HIGH_FAILURE_RATE"

    assert alerts.list_alerts(status="RESOLVED") == []
    assert alerts.list_alerts(severity="WARNING") == []


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"limit": 0}, "Limit"),
        ({"limit": 501}, "Limit"),
        ({"offset": -1}, "Offset"),
        ({"status": "UNKNOWN"}, "status"),
        ({"severity": "UNKNOWN"}, "severity"),
        ({"deployment_id": " "}, "Deployment ID"),
    ],
)
def test_list_alerts_validates_filters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        alerts.list_alerts(**kwargs)


@pytest.mark.parametrize(
    "deployment_id, alert_list, evaluated_at, message",
    [
        (" ", [], "2026-12-21T10:00:00+00:00", "Deployment ID"),
        ("missing-deployment", [], "2026-12-21T10:00:00+00:00", "not found"),
        ("deployment-test-001", None, "2026-12-21T10:00:00+00:00", "list"),
        ("deployment-test-001", [], "invalid", "ISO 8601"),
        ("deployment-test-001", [], "2026-12-21T10:00:00", "timezone"),
        ("deployment-test-001", ["invalid"], "2026-12-21T10:00:00+00:00", "object"),
    ],
)
def test_synchronize_alerts_validates_input(
    deployment_id,
    alert_list,
    evaluated_at,
    message,
):
    with pytest.raises(ValueError, match=message):
        alerts.synchronize_alerts(
            deployment_id,
            alert_list,
            evaluated_at,
        )


def test_synchronize_alerts_rejects_invalid_severity(sample_alert):
    invalid_alert = {**sample_alert, "severity": "URGENT"}

    with pytest.raises(ValueError, match="severity"):
        alerts.synchronize_alerts(
            "deployment-test-001",
            [invalid_alert],
            "2026-12-21T10:00:00+00:00",
        )


def test_synchronize_alerts_rejects_non_json_values(sample_alert):
    invalid_alert = {**sample_alert, "value": float("nan")}

    with pytest.raises(ValueError, match="valid JSON"):
        alerts.synchronize_alerts(
            "deployment-test-001",
            [invalid_alert],
            "2026-12-21T10:00:00+00:00",
        )


def test_get_alert_handles_malformed_json_fields(sample_alert):
    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )
    alert_id = alerts.list_alerts()[0]["alert_id"]

    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            UPDATE model_alerts
            SET value = ?, threshold = ?, alert_data = ?
            WHERE alert_id = ?
            """,
            (
                "{malformed",
                "[malformed",
                "[]",
                alert_id,
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = alerts.get_alert(alert_id)

    assert result is not None
    assert result["value"] is None
    assert result["threshold"] is None
    assert result["alert_data"] == {}


def test_list_alerts_handles_malformed_json_fields(sample_alert):
    alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )
    alert_id = alerts.list_alerts()[0]["alert_id"]

    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            UPDATE model_alerts
            SET value = ?, threshold = ?, alert_data = ?
            WHERE alert_id = ?
            """,
            (
                "{malformed",
                "[malformed",
                "{malformed",
                alert_id,
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = alerts.list_alerts()

    assert len(result) == 1
    assert result[0]["value"] is None
    assert result[0]["threshold"] is None
    assert result[0]["alert_data"] == {}


def test_list_alerts_preserves_valid_alert_when_another_has_malformed_json(
    sample_alert,
):
    valid_alert = alerts.synchronize_alerts(
        "deployment-test-001",
        [sample_alert],
        "2026-12-21T10:00:00+00:00",
    )
    assert valid_alert["created"] == 1

    malformed_alert = {
        **sample_alert,
        "code": "HIGH_LATENCY",
        "metric": "average_latency_ms",
        "value": 3500.0,
    }
    alerts.synchronize_alerts(
        "deployment-test-001",
        [malformed_alert],
        "2026-12-21T10:05:00+00:00",
    )

    records = alerts.list_alerts()
    malformed_record = next(
        record for record in records
        if record["code"] == "HIGH_LATENCY"
    )

    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            UPDATE model_alerts
            SET value = ?, threshold = ?, alert_data = ?
            WHERE alert_id = ?
            """,
            (
                "{malformed",
                "[malformed",
                "{malformed",
                malformed_record["alert_id"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = alerts.list_alerts()

    assert len(result) == 2
    valid_record = next(
        record for record in result
        if record["code"] == "HIGH_FAILURE_RATE"
    )
    malformed_record = next(
        record for record in result
        if record["code"] == "HIGH_LATENCY"
    )
    assert valid_record["value"] == 12.5
    assert malformed_record["value"] is None
    assert malformed_record["threshold"] is None
    assert malformed_record["alert_data"] == {}

import pytest

from app.services import ml_deployment_service as deployments
from app.services import ml_monitoring_history_service as history


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    database_dir = tmp_path / "model_studio"
    database_path = database_dir / "deployments.db"

    monkeypatch.setattr(deployments, "DATABASE_DIR", database_dir)
    monkeypatch.setattr(deployments, "DATABASE_PATH", database_path)

    deployments.initialize_deployment_database()
    history.initialize_monitoring_history_database()


@pytest.fixture
def health_result():
    return {
        "deployment": {
            "deployment_id": "deployment-test-001",
            "deployment_name": "Test deployment",
            "model_name": "devforge-model",
            "model_version": "1",
            "status": "ACTIVE",
        },
        "health_status": "WARNING",
        "evaluated_at": "2026-12-21T10:00:00+00:00",
        "metrics": {
            "total_requests": 10,
            "success_rate": 90.0,
        },
        "input_statistics": {
            "feature_a": {"mean": 12.5},
        },
        "drift": {
            "overall_drift_level": "MODERATE",
        },
        "alert_count": 1,
        "alerts": [
            {
                "code": "LOW_CONFIDENCE_DATA_DRIFT",
                "severity": "WARNING",
            }
        ],
        "filters": {},
    }


@pytest.fixture
def monitoring_snapshot(health_result):
    return history.create_monitoring_snapshot(health_result)


def test_initialize_monitoring_history_database_is_idempotent():
    history.initialize_monitoring_history_database()
    history.initialize_monitoring_history_database()


def test_create_monitoring_snapshot_persists_complete_health_result(
    health_result,
):
    result = history.create_monitoring_snapshot(health_result)

    assert result["deployment_id"] == "deployment-test-001"
    assert result["health_status"] == "WARNING"
    assert result["evaluated_at"] == health_result["evaluated_at"]
    assert result["snapshot_data"] == health_result
    assert len(result["snapshot_id"]) == 36
    assert result["created_at"]


def test_get_monitoring_snapshot_returns_persisted_snapshot(
    monitoring_snapshot,
    health_result,
):
    result = history.get_monitoring_snapshot(
        monitoring_snapshot["snapshot_id"]
    )

    assert result is not None
    assert result["snapshot_id"] == monitoring_snapshot["snapshot_id"]
    assert result["snapshot_data"] == health_result


def test_get_monitoring_snapshot_returns_none_for_unknown_id():
    result = history.get_monitoring_snapshot("unknown-snapshot")

    assert result is None


def test_get_monitoring_snapshot_returns_none_for_malformed_json(
    monitoring_snapshot,
):
    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            UPDATE model_monitoring_snapshots
            SET snapshot_data = ?
            WHERE snapshot_id = ?
            """,
            (
                "{malformed",
                monitoring_snapshot["snapshot_id"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = history.get_monitoring_snapshot(
        monitoring_snapshot["snapshot_id"]
    )

    assert result is None


def test_list_monitoring_snapshots_returns_records(
    monitoring_snapshot,
):
    result = history.list_monitoring_snapshots()

    assert len(result) == 1
    assert result[0]["snapshot_id"] == monitoring_snapshot["snapshot_id"]


def test_list_monitoring_snapshots_excludes_malformed_json(
    monitoring_snapshot,
):
    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            UPDATE model_monitoring_snapshots
            SET snapshot_data = ?
            WHERE snapshot_id = ?
            """,
            (
                "{malformed",
                monitoring_snapshot["snapshot_id"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = history.list_monitoring_snapshots()

    assert result == []


def test_list_monitoring_snapshots_preserves_valid_records_when_one_is_malformed(
    health_result,
):
    valid_result = {
        **health_result,
        "evaluated_at": "2026-12-21T10:00:00+00:00",
    }
    valid = history.create_monitoring_snapshot(valid_result)

    malformed_result = {
        **health_result,
        "evaluated_at": "2026-12-21T11:00:00+00:00",
    }
    malformed = history.create_monitoring_snapshot(malformed_result)

    connection = deployments.get_database_connection()
    try:
        connection.execute(
            """
            UPDATE model_monitoring_snapshots
            SET snapshot_data = ?
            WHERE snapshot_id = ?
            """,
            (
                "[malformed",
                malformed["snapshot_id"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = history.list_monitoring_snapshots()

    assert [snapshot["snapshot_id"] for snapshot in result] == [
        valid["snapshot_id"]
    ]


def test_list_monitoring_snapshots_filters_by_deployment(
    monitoring_snapshot,
    health_result,
):
    another_result = {
        **health_result,
        "deployment": {
            **health_result["deployment"],
            "deployment_id": "deployment-test-002",
        },
    }
    history.create_monitoring_snapshot(another_result)

    result = history.list_monitoring_snapshots(
        deployment_id="deployment-test-001"
    )

    assert len(result) == 1
    assert result[0]["deployment_id"] == "deployment-test-001"


def test_list_monitoring_snapshots_supports_pagination(
    health_result,
):
    for index in range(3):
        result = {
            **health_result,
            "evaluated_at": f"2026-12-21T10:0{index}:00+00:00",
        }
        history.create_monitoring_snapshot(result)

    first_page = history.list_monitoring_snapshots(limit=2, offset=0)
    second_page = history.list_monitoring_snapshots(limit=2, offset=2)

    assert len(first_page) == 2
    assert len(second_page) == 1


def test_list_monitoring_snapshots_orders_newest_first(
    health_result,
):
    for minute in (0, 1, 2):
        result = {
            **health_result,
            "evaluated_at": f"2026-12-21T10:0{minute}:00+00:00",
        }
        history.create_monitoring_snapshot(result)

    snapshots = history.list_monitoring_snapshots()

    assert [
        snapshot["evaluated_at"] for snapshot in snapshots
    ] == [
        "2026-12-21T10:02:00+00:00",
        "2026-12-21T10:01:00+00:00",
        "2026-12-21T10:00:00+00:00",
    ]


@pytest.mark.parametrize(
    "health_result, message",
    [
        (None, "dictionary"),
        ({}, "deployment details"),
        ({"deployment": {}}, "deployment ID"),
        (
            {
                "deployment": {"deployment_id": "deployment-001"},
            },
            "health status",
        ),
        (
            {
                "deployment": {"deployment_id": "deployment-001"},
                "health_status": "HEALTHY",
            },
            "evaluation timestamp",
        ),
    ],
)
def test_create_monitoring_snapshot_rejects_invalid_health_result(
    health_result,
    message,
):
    with pytest.raises(ValueError, match=message):
        history.create_monitoring_snapshot(health_result)


def test_create_monitoring_snapshot_rejects_non_json_values(
    health_result,
):
    health_result["metrics"]["invalid"] = float("nan")

    with pytest.raises(ValueError, match="JSON-compatible"):
        history.create_monitoring_snapshot(health_result)


def test_list_monitoring_snapshots_rejects_invalid_limit():
    with pytest.raises(ValueError, match="Limit"):
        history.list_monitoring_snapshots(limit=0)


def test_list_monitoring_snapshots_rejects_negative_offset():
    with pytest.raises(ValueError, match="Offset"):
        history.list_monitoring_snapshots(offset=-1)



def test_list_monitoring_snapshots_filters_by_date_range(health_result):
    for minute in (0, 1, 2):
        result = {
            **health_result,
            "evaluated_at": f"2026-12-21T10:0{minute}:00+00:00",
        }
        history.create_monitoring_snapshot(result)

    snapshots = history.list_monitoring_snapshots(
        start_time="2026-12-21T10:01:00Z",
        end_time="2026-12-21T10:02:00Z",
    )

    assert len(snapshots) == 2
    assert {
        snapshot["evaluated_at"] for snapshot in snapshots
    } == {
        "2026-12-21T10:01:00+00:00",
        "2026-12-21T10:02:00+00:00",
    }


def test_list_monitoring_snapshots_rejects_invalid_timestamp():
    with pytest.raises(ValueError, match="valid ISO 8601"):
        history.list_monitoring_snapshots(
            start_time="not-a-date",
        )


def test_list_monitoring_snapshots_rejects_timezone_naive_timestamp():
    with pytest.raises(ValueError, match="timezone"):
        history.list_monitoring_snapshots(
            start_time="2026-12-21T10:00:00",
        )


def test_list_monitoring_snapshots_rejects_reversed_date_range():
    with pytest.raises(ValueError, match="cannot be later"):
        history.list_monitoring_snapshots(
            start_time="2026-12-21T12:00:00Z",
            end_time="2026-12-21T10:00:00Z",
        )

def test_get_monitoring_analytics_aggregates_snapshots(
    health_result,
):
    first = {
        **health_result,
        "health_status": "WARNING",
        "evaluated_at": "2026-12-21T10:00:00+00:00",
        "alerts": [
            {"code": "DRIFT", "severity": "WARNING"},
            {"code": "LATENCY", "severity": "CRITICAL"},
        ],
    }
    second = {
        **health_result,
        "health_status": "HEALTHY",
        "evaluated_at": "2026-12-21T11:00:00+00:00",
        "alerts": [],
    }

    history.create_monitoring_snapshot(first)
    history.create_monitoring_snapshot(second)

    result = history.get_monitoring_analytics()

    assert result["summary"] == {
        "snapshot_count": 2,
        "alert_count": 2,
        "deployment_count": 1,
    }
    assert result["health_distribution"] == {
        "HEALTHY": 1,
        "WARNING": 1,
        "CRITICAL": 0,
    }
    assert result["alert_severity_distribution"] == {
        "CRITICAL": 1,
        "WARNING": 1,
        "INFO": 0,
    }
    assert len(result["daily_trends"]) == 1
    assert result["daily_trends"][0]["snapshot_count"] == 2
    assert result["daily_trends"][0]["alert_count"] == 2


def test_get_monitoring_analytics_returns_empty_defaults():
    result = history.get_monitoring_analytics()

    assert result == {
        "filters": {
            "deployment_id": None,
            "start_time": None,
            "end_time": None,
        },
        "summary": {
            "snapshot_count": 0,
            "alert_count": 0,
            "deployment_count": 0,
        },
        "health_distribution": {
            "HEALTHY": 0,
            "WARNING": 0,
            "CRITICAL": 0,
        },
        "alert_severity_distribution": {
            "CRITICAL": 0,
            "WARNING": 0,
            "INFO": 0,
        },
        "deployment_breakdown": [],
        "daily_trends": [],
    }


def test_get_monitoring_analytics_aggregates_multiple_deployments_and_filters(
    health_result,
):
    first = {
        **health_result,
        "deployment": {**health_result["deployment"], "deployment_id": "deployment-A"},
        "health_status": "WARNING",
        "evaluated_at": "2026-12-21T10:00:00+00:00",
        "alerts": [{"code": "DRIFT", "severity": "WARNING"}],
    }
    second = {
        **health_result,
        "deployment": {**health_result["deployment"], "deployment_id": "deployment-A"},
        "health_status": "CRITICAL",
        "evaluated_at": "2026-12-22T10:00:00+00:00",
        "alerts": [{"code": "LATENCY", "severity": "CRITICAL"}],
    }
    third = {
        **health_result,
        "deployment": {**health_result["deployment"], "deployment_id": "deployment-B"},
        "health_status": "HEALTHY",
        "evaluated_at": "2026-12-22T11:00:00+00:00",
        "alerts": [],
    }

    for snapshot in (first, second, third):
        history.create_monitoring_snapshot(snapshot)

    result = history.get_monitoring_analytics()

    assert result["summary"] == {
        "snapshot_count": 3,
        "alert_count": 2,
        "deployment_count": 2,
    }
    assert result["deployment_breakdown"] == [
        {"deployment_id": "deployment-A", "snapshot_count": 2},
        {"deployment_id": "deployment-B", "snapshot_count": 1},
    ]
    assert result["daily_trends"] == [
        {
            "date": "2026-12-21",
            "snapshot_count": 1,
            "healthy_count": 0,
            "warning_count": 1,
            "critical_count": 0,
            "alert_count": 1,
        },
        {
            "date": "2026-12-22",
            "snapshot_count": 2,
            "healthy_count": 1,
            "warning_count": 0,
            "critical_count": 1,
            "alert_count": 1,
        },
    ]

    filtered = history.get_monitoring_analytics(
        deployment_id="deployment-A",
        start_time="2026-12-22T00:00:00+00:00",
        end_time="2026-12-22T23:59:59+00:00",
    )

    assert filtered["summary"] == {
        "snapshot_count": 1,
        "alert_count": 1,
        "deployment_count": 1,
    }
    assert filtered["health_distribution"] == {
        "HEALTHY": 0,
        "WARNING": 0,
        "CRITICAL": 1,
    }
    assert filtered["alert_severity_distribution"] == {
        "CRITICAL": 1,
        "WARNING": 0,
        "INFO": 0,
    }
    assert filtered["deployment_breakdown"] == [
        {"deployment_id": "deployment-A", "snapshot_count": 1},
    ]
    assert len(filtered["daily_trends"]) == 1
    assert filtered["daily_trends"][0]["date"] == "2026-12-22"


@pytest.mark.parametrize(
    "snapshot_data",
    [
        "[]",
        "null",
        "42",
        '"text"',
    ],
)
def test_get_monitoring_analytics_handles_non_object_snapshot_data(
    monitoring_snapshot,
    snapshot_data,
):
    connection = deployments.get_database_connection()

    try:
        connection.execute(
            """
            UPDATE model_monitoring_snapshots
            SET snapshot_data = ?
            WHERE snapshot_id = ?
            """,
            (
                snapshot_data,
                monitoring_snapshot["snapshot_id"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = history.get_monitoring_analytics()

    assert result["summary"]["snapshot_count"] == 1
    assert result["summary"]["alert_count"] == 0


def test_get_monitoring_analytics_ignores_malformed_alert_entries(
    health_result,
):
    snapshot = {
        **health_result,
        "alerts": [
            {"code": "DRIFT", "severity": "WARNING"},
            "malformed",
            None,
            42,
        ],
    }

    history.create_monitoring_snapshot(snapshot)

    result = history.get_monitoring_analytics()

    assert result["summary"]["alert_count"] == 1
    assert result["alert_severity_distribution"] == {
        "CRITICAL": 0,
        "WARNING": 1,
        "INFO": 0,
    }
    assert result["daily_trends"][0]["alert_count"] == 1


def test_get_monitoring_analytics_ignores_unrecognized_alert_severity(
    health_result,
):
    snapshot = {
        **health_result,
        "alerts": [
            {"code": "DRIFT", "severity": "URGENT"},
            {"code": "LATENCY", "severity": "WARNING"},
        ],
    }

    history.create_monitoring_snapshot(snapshot)

    result = history.get_monitoring_analytics()

    assert result["summary"]["alert_count"] == 2
    assert result["alert_severity_distribution"] == {
        "CRITICAL": 0,
        "WARNING": 1,
        "INFO": 0,
    }
    assert result["daily_trends"][0]["alert_count"] == 2

@pytest.mark.parametrize(
    "health_status",
    [
        "UNKNOWN",
        "DEGRADED",
    ],
)
def test_get_monitoring_analytics_ignores_unrecognized_health_status(
    monitoring_snapshot,
    health_status,
):
    connection = deployments.get_database_connection()

    try:
        connection.execute(
            """
            UPDATE model_monitoring_snapshots
            SET health_status = ?
            WHERE snapshot_id = ?
            """,
            (
                health_status,
                monitoring_snapshot["snapshot_id"],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    result = history.get_monitoring_analytics()

    assert result["summary"]["snapshot_count"] == 1
    assert result["summary"]["deployment_count"] == 1
    assert result["health_distribution"] == {
        "HEALTHY": 0,
        "WARNING": 0,
        "CRITICAL": 0,
    }
    assert result["daily_trends"] == [
        {
            "date": monitoring_snapshot["evaluated_at"][:10],
            "snapshot_count": 1,
            "healthy_count": 0,
            "warning_count": 0,
            "critical_count": 0,
            "alert_count": 1,
        }
    ]

import sqlite3
from datetime import date
import pytest

from app.services import usage_analytics_store


@pytest.fixture
def isolated_usage_database(tmp_path, monkeypatch):
    database_path = tmp_path / "test_usage_analytics.db"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        usage_analytics_store,
        "get_database_connection",
        get_test_connection,
    )

    usage_analytics_store.initialize_usage_database()

    return database_path


def test_record_model_attempt_persists_usage(
    isolated_usage_database,
):
    attempt = usage_analytics_store.record_model_attempt(
        generation_id="generation-001",
        conversation_id="conversation-001",
        model_id="gemini-3.8-flash",
        strategy="selected",
        attempt_number=1,
        status="success",
        input_tokens=120,
        output_tokens=80,
        total_tokens=200,
        duration_ms=1250.5,
    )

    assert attempt["id"]
    assert attempt["generation_id"] == "generation-001"
    assert attempt["conversation_id"] == "conversation-001"
    assert attempt["model_id"] == "gemini-3.8-flash"
    assert attempt["input_tokens"] == 120
    assert attempt["output_tokens"] == 80
    assert attempt["total_tokens"] == 200
    assert attempt["duration_ms"] == 1250.5
    assert attempt["estimated_cost_usd"] is None
    assert attempt["source"] == "playground"

    connection = sqlite3.connect(isolated_usage_database)

    try:
        row = connection.execute(
            """
            SELECT model_id, status, total_tokens
            FROM playground_model_attempts
            WHERE id = ?
            """,
            (attempt["id"],),
        ).fetchone()
    finally:
        connection.close()

    assert row == ("gemini-3.8-flash", "success", 200)


def test_record_fallback_attempts_independently(
    isolated_usage_database,
):
    generation_id = "generation-fallback"

    first = usage_analytics_store.record_model_attempt(
        generation_id=generation_id,
        model_id="gemini-3.8-flash",
        attempt_number=1,
        status="timeout",
        error_category="timeout",
        duration_ms=20000,
    )

    second = usage_analytics_store.record_model_attempt(
        generation_id=generation_id,
        model_id="gemini-3.5-flash-lite",
        attempt_number=2,
        status="success",
        input_tokens=50,
        output_tokens=100,
        total_tokens=150,
    )

    result = usage_analytics_store.list_model_attempts()

    assert result["total"] == 2
    assert {item["id"] for item in result["attempts"]} == {
        first["id"],
        second["id"],
    }

    attempts = {
        item["attempt_number"]: item
        for item in result["attempts"]
    }

    assert attempts[1]["status"] == "timeout"
    assert attempts[1]["error_category"] == "timeout"
    assert attempts[2]["status"] == "success"
    assert attempts[2]["total_tokens"] == 150


def test_unknown_usage_values_remain_null(
    isolated_usage_database,
):
    attempt = usage_analytics_store.record_model_attempt(
        generation_id="generation-unknown",
        model_id="gemini-3.8-flash",
    )

    assert attempt["input_tokens"] is None
    assert attempt["output_tokens"] is None
    assert attempt["total_tokens"] is None
    assert attempt["estimated_cost_usd"] is None


def test_list_model_attempts_paginates(
    isolated_usage_database,
):
    for index in range(3):
        usage_analytics_store.record_model_attempt(
            generation_id=f"generation-{index}",
            model_id="gemini-3.8-flash",
        )

    result = usage_analytics_store.list_model_attempts(
        limit=2,
        offset=1,
    )

    assert result["total"] == 3
    assert result["limit"] == 2
    assert result["offset"] == 1
    assert len(result["attempts"]) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": "unknown"},
        {"attempt_number": 0},
        {"input_tokens": -1},
        {"output_tokens": -1},
        {"total_tokens": -1},
        {"duration_ms": -1},
        {"estimated_cost_usd": -0.01},
    ],
)
def test_record_model_attempt_rejects_invalid_values(
    isolated_usage_database,
    kwargs,
):
    with pytest.raises(ValueError):
        usage_analytics_store.record_model_attempt(
            generation_id="generation-invalid",
            model_id="gemini-3.8-flash",
            **kwargs,
        )


@pytest.mark.parametrize(
    "limit, offset",
    [
        (0, 0),
        (501, 0),
        (10, -1),
    ],
)
def test_list_model_attempts_rejects_invalid_pagination(
    isolated_usage_database,
    limit,
    offset,
):
    with pytest.raises(ValueError):
        usage_analytics_store.list_model_attempts(
            limit=limit,
            offset=offset,
        )

def test_usage_summary_returns_empty_database_defaults(
    isolated_usage_database,
):
    summary = usage_analytics_store.get_usage_summary()

    assert summary["total_generations"] == 0
    assert summary["successful_generations"] == 0
    assert summary["failed_generations"] == 0
    assert summary["fallback_attempted_generations"] == 0
    assert summary["fallback_recovered_generations"] == 0
    assert summary["total_attempts"] == 0
    assert summary["successful_attempts"] == 0
    assert summary["failed_attempts"] == 0
    assert summary["timeout_attempts"] == 0
    assert summary["input_tokens"] is None
    assert summary["output_tokens"] is None
    assert summary["total_tokens"] is None
    assert summary["average_duration_ms"] is None
    assert summary["estimated_cost_usd"] is None
    assert summary["priced_attempts"] == 0


def test_usage_summary_aggregates_attempts(
    isolated_usage_database,
):
    usage_analytics_store.record_model_attempt(
        generation_id="generation-summary",
        model_id="gemini-3.8-flash",
        attempt_number=1,
        status="timeout",
        duration_ms=1000,
    )

    usage_analytics_store.record_model_attempt(
        generation_id="generation-summary",
        model_id="gemini-3.5-flash-lite",
        attempt_number=2,
        status="success",
        input_tokens=120,
        output_tokens=80,
        total_tokens=200,
        duration_ms=500,
        estimated_cost_usd=0.002,
    )

    summary = usage_analytics_store.get_usage_summary()

    assert summary["total_generations"] == 1
    assert summary["successful_generations"] == 1
    assert summary["failed_generations"] == 0
    assert summary["fallback_attempted_generations"] == 1
    assert summary["fallback_recovered_generations"] == 1
    assert summary["total_attempts"] == 2
    assert summary["successful_attempts"] == 1
    assert summary["failed_attempts"] == 0
    assert summary["timeout_attempts"] == 1
    assert summary["input_tokens"] == 120
    assert summary["output_tokens"] == 80
    assert summary["total_tokens"] == 200
    assert summary["average_duration_ms"] == 750
    assert summary["estimated_cost_usd"] == pytest.approx(0.002)
    assert summary["priced_attempts"] == 1


def test_usage_by_model_groups_attempts(
    isolated_usage_database,
):
    usage_analytics_store.record_model_attempt(
        generation_id="generation-model-1",
        model_id="gemini-3.8-flash",
        status="success",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    usage_analytics_store.record_model_attempt(
        generation_id="generation-model-2",
        model_id="gemini-3.8-flash",
        status="timeout",
        duration_ms=20000,
    )

    usage_analytics_store.record_model_attempt(
        generation_id="generation-model-3",
        model_id="gemini-3.5-flash-lite",
        status="success",
        input_tokens=30,
        output_tokens=20,
        total_tokens=50,
        estimated_cost_usd=0.001,
    )

    models = usage_analytics_store.get_usage_by_model()

    assert len(models) == 2

    by_model = {
        item["model_id"]: item
        for item in models
    }

    primary = by_model["gemini-3.8-flash"]

    assert primary["total_attempts"] == 2
    assert primary["successful_attempts"] == 1
    assert primary["timeout_attempts"] == 1
    assert primary["total_tokens"] == 150
    assert primary["estimated_cost_usd"] is None
    assert primary["priced_attempts"] == 0

    fallback = by_model["gemini-3.5-flash-lite"]

    assert fallback["total_attempts"] == 1
    assert fallback["total_generations"] == 1
    assert fallback["total_tokens"] == 50
    assert fallback["estimated_cost_usd"] == pytest.approx(0.001)
    assert fallback["priced_attempts"] == 1


def test_daily_usage_groups_attempts_by_utc_date(
    isolated_usage_database,
    monkeypatch,
):
    dates = iter([
        "2026-12-22T10:00:00+00:00",
        "2026-12-22T12:00:00+00:00",
        "2026-12-23T08:00:00+00:00",
    ])

    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: next(dates),
    )

    usage_analytics_store.record_model_attempt(
        generation_id="generation-daily-1",
        model_id="gemini-3.8-flash",
        status="success",
        total_tokens=100,
    )

    usage_analytics_store.record_model_attempt(
        generation_id="generation-daily-2",
        model_id="gemini-3.8-flash",
        status="timeout",
    )

    usage_analytics_store.record_model_attempt(
        generation_id="generation-daily-3",
        model_id="gemini-3.5-flash-lite",
        status="success",
        total_tokens=50,
        estimated_cost_usd=0.001,
    )

    daily = usage_analytics_store.get_daily_usage()

    assert len(daily) == 2

    assert daily[0]["usage_date"] == "2026-12-22"
    assert daily[0]["total_attempts"] == 2
    assert daily[0]["total_generations"] == 2
    assert daily[0]["successful_attempts"] == 1
    assert daily[0]["timeout_attempts"] == 1
    assert daily[0]["total_tokens"] == 100
    assert daily[0]["estimated_cost_usd"] is None

    assert daily[1]["usage_date"] == "2026-12-23"
    assert daily[1]["total_attempts"] == 1
    assert daily[1]["total_tokens"] == 50
    assert daily[1]["estimated_cost_usd"] == pytest.approx(0.001)

def test_date_filters_apply_consistently_across_store_queries(
    isolated_usage_database,
    monkeypatch,
):
    timestamps = iter([
        "2026-12-19T23:59:59+00:00",
        "2026-12-20T00:00:00+00:00",
        "2026-12-22T12:00:00+00:00",
        "2026-12-25T23:59:59+00:00",
        "2026-12-26T00:00:00+00:00",
    ])

    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: next(timestamps),
    )

    for index in range(5):
        usage_analytics_store.record_model_attempt(
            generation_id=f"date-generation-{index}",
            model_id=(
                "gemini-3.8-flash"
                if index % 2 == 0
                else "gemini-3.5-flash-lite"
            ),
            status="success",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            duration_ms=100,
        )

    start = date(2026, 12, 20)
    end = date(2026, 12, 25)

    history = usage_analytics_store.list_model_attempts(
        start_date=start,
        end_date=end,
    )

    summary = usage_analytics_store.get_usage_summary(
        start_date=start,
        end_date=end,
    )

    models = usage_analytics_store.get_usage_by_model(
        start_date=start,
        end_date=end,
    )

    daily = usage_analytics_store.get_daily_usage(
        start_date=start,
        end_date=end,
    )

    assert history["total"] == 3
    assert len(history["attempts"]) == 3

    assert summary["total_attempts"] == 3
    assert summary["total_generations"] == 3

    assert sum(model["total_attempts"] for model in models) == 3

    assert [item["usage_date"] for item in daily] == [
        "2026-12-20",
        "2026-12-22",
        "2026-12-25",
    ]

    assert sum(item["total_attempts"] for item in daily) == 3


def test_date_filtered_history_paginates_filtered_records(
    isolated_usage_database,
    monkeypatch,
):
    timestamps = iter([
        "2026-12-19T10:00:00+00:00",
        "2026-12-20T10:00:00+00:00",
        "2026-12-21T10:00:00+00:00",
        "2026-12-22T10:00:00+00:00",
        "2026-12-23T10:00:00+00:00",
    ])

    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: next(timestamps),
    )

    for index in range(5):
        usage_analytics_store.record_model_attempt(
            generation_id=f"pagination-generation-{index}",
            model_id="gemini-3.8-flash",
        )

    result = usage_analytics_store.list_model_attempts(
        limit=1,
        offset=1,
        start_date=date(2026, 12, 20),
        end_date=date(2026, 12, 22),
    )

    assert result["total"] == 3
    assert result["limit"] == 1
    assert result["offset"] == 1
    assert len(result["attempts"]) == 1


def test_date_filter_returns_empty_results_when_no_records_match(
    isolated_usage_database,
    monkeypatch,
):
    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: "2026-12-19T12:00:00+00:00",
    )

    usage_analytics_store.record_model_attempt(
        generation_id="outside-date-range",
        model_id="gemini-3.8-flash",
    )

    start = date(2026, 12, 20)
    end = date(2026, 12, 25)

    assert usage_analytics_store.list_model_attempts(
        start_date=start,
        end_date=end,
    )["total"] == 0

    summary = usage_analytics_store.get_usage_summary(
        start_date=start,
        end_date=end,
    )

    assert summary["total_attempts"] == 0
    assert summary["total_generations"] == 0

    assert usage_analytics_store.get_usage_by_model(
        start_date=start,
        end_date=end,
    ) == []

    assert usage_analytics_store.get_daily_usage(
        start_date=start,
        end_date=end,
    ) == []

def test_list_all_model_attempts_returns_more_than_500_records(
    isolated_usage_database,
):
    for index in range(505):
        usage_analytics_store.record_model_attempt(
            generation_id=f"csv-generation-{index}",
            model_id="gemini-3.8-flash",
            status="success",
            total_tokens=10,
        )

    attempts = usage_analytics_store.list_all_model_attempts()

    assert len(attempts) == 505
    assert len({attempt["generation_id"] for attempt in attempts}) == 505


def test_list_all_model_attempts_applies_date_filters(
    isolated_usage_database,
    monkeypatch,
):
    timestamps = iter([
        "2026-12-19T23:59:59+00:00",
        "2026-12-20T10:00:00+00:00",
        "2026-12-25T23:59:59+00:00",
        "2026-12-26T00:00:00+00:00",
    ])

    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: next(timestamps),
    )

    for index in range(4):
        usage_analytics_store.record_model_attempt(
            generation_id=f"csv-date-generation-{index}",
            model_id="gemini-3.8-flash",
        )

    attempts = usage_analytics_store.list_all_model_attempts(
        start_date=date(2026, 12, 20),
        end_date=date(2026, 12, 25),
    )

    assert len(attempts) == 2
    assert {
        attempt["generation_id"] for attempt in attempts
    } == {
        "csv-date-generation-1",
        "csv-date-generation-2",
    }

def test_provider_performance_groups_attempts(isolated_usage_database):
    usage_analytics_store.record_model_attempt(
        generation_id="provider-generation-1",
        model_id="gemini-test",
        provider="gemini",
        status="success",
        duration_ms=100,
        total_tokens=30,
    )
    usage_analytics_store.record_model_attempt(
        generation_id="provider-generation-2",
        model_id="gemini-test",
        provider="gemini",
        status="timeout",
        duration_ms=20000,
    )
    usage_analytics_store.record_model_attempt(
        generation_id="provider-generation-3",
        model_id="other-test",
        provider="openai",
        status="success",
        duration_ms=500,
        total_tokens=20,
    )

    results = usage_analytics_store.get_provider_performance()
    by_provider = {item["provider"]: item for item in results}

    assert by_provider["gemini"]["total_attempts"] == 2
    assert by_provider["gemini"]["total_generations"] == 2
    assert by_provider["gemini"]["successful_attempts"] == 1
    assert by_provider["gemini"]["timeout_attempts"] == 1
    assert by_provider["gemini"]["success_rate_pct"] == 50.0
    assert by_provider["openai"]["total_attempts"] == 1
    assert by_provider["openai"]["success_rate_pct"] == 100.0


def test_model_reliability_trends_group_by_day(
    isolated_usage_database,
    monkeypatch,
):
    timestamps = iter([
        "2026-12-24T10:00:00+00:00",
        "2026-12-24T11:00:00+00:00",
        "2026-12-25T09:00:00+00:00",
    ])
    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: next(timestamps),
    )

    usage_analytics_store.record_model_attempt(
        generation_id="reliability-generation-1",
        model_id="gemini-test",
        provider="gemini",
        status="success",
    )
    usage_analytics_store.record_model_attempt(
        generation_id="reliability-generation-2",
        model_id="gemini-test",
        provider="gemini",
        status="timeout",
    )
    usage_analytics_store.record_model_attempt(
        generation_id="reliability-generation-3",
        model_id="gemini-test",
        provider="gemini",
        status="failed",
    )

    results = usage_analytics_store.get_model_reliability_trends()

    assert len(results) == 2
    assert results[0]["usage_date"] == "2026-12-24"
    assert results[0]["total_attempts"] == 2
    assert results[0]["successful_attempts"] == 1
    assert results[0]["timeout_attempts"] == 1
    assert results[0]["success_rate_pct"] == 50.0
    assert results[0]["failure_rate_pct"] == 50.0
    assert results[1]["usage_date"] == "2026-12-25"
    assert results[1]["failed_attempts"] == 1


def test_fallback_trends_count_generations_once(
    isolated_usage_database,
    monkeypatch,
):
    timestamps = iter([
        "2026-12-24T10:00:00+00:00",
        "2026-12-24T10:00:01+00:00",
        "2026-12-24T11:00:00+00:00",
        "2026-12-24T11:00:01+00:00",
        "2026-12-24T12:00:00+00:00",
    ])
    monkeypatch.setattr(
        usage_analytics_store,
        "_now",
        lambda: next(timestamps),
    )

    usage_analytics_store.record_model_attempt(
        generation_id="fallback-recovered",
        model_id="primary",
        provider="gemini",
        attempt_number=1,
        status="timeout",
    )
    usage_analytics_store.record_model_attempt(
        generation_id="fallback-recovered",
        model_id="fallback",
        provider="gemini",
        attempt_number=2,
        status="success",
    )
    usage_analytics_store.record_model_attempt(
        generation_id="fallback-not-recovered",
        model_id="primary",
        provider="gemini",
        attempt_number=1,
        status="failed",
    )
    usage_analytics_store.record_model_attempt(
        generation_id="fallback-not-recovered",
        model_id="fallback",
        provider="gemini",
        attempt_number=2,
        status="timeout",
    )
    usage_analytics_store.record_model_attempt(
        generation_id="no-fallback",
        model_id="primary",
        provider="gemini",
        attempt_number=1,
        status="success",
    )

    results = usage_analytics_store.get_fallback_trends()
    assert len(results) == 1

    daily = results[0]
    assert daily["usage_date"] == "2026-12-24"
    assert daily["total_generations"] == 3
    assert daily["fallback_attempted_generations"] == 2
    assert daily["fallback_recovered_generations"] == 1
    assert daily["fallback_recovery_rate_pct"] == 50.0


def test_latency_percentiles_use_individual_attempts(
    isolated_usage_database,
):
    attempts = [
        ("latency-1", "gemini", "success", 100),
        ("latency-2", "gemini", "timeout", 20000),
        ("latency-3", "gemini", "failed", 200),
        ("latency-4", "openai", "success", 300),
        ("latency-5", "openai", "success", None),
    ]

    for generation_id, provider, status, duration in attempts:
        usage_analytics_store.record_model_attempt(
            generation_id=generation_id,
            model_id="latency-test",
            provider=provider,
            status=status,
            duration_ms=duration,
        )

    results = usage_analytics_store.get_latency_percentiles()

    assert results["overall"] == {
        "sample_count": 4,
        "p50_ms": 200.0,
        "p95_ms": 20000.0,
        "p99_ms": 20000.0,
    }

    by_provider = {
        item["provider"]: item
        for item in results["by_provider"]
    }

    assert by_provider["gemini"]["sample_count"] == 3
    assert by_provider["gemini"]["p50_ms"] == 200.0
    assert by_provider["gemini"]["p95_ms"] == 20000.0
    assert by_provider["openai"]["sample_count"] == 1
    assert by_provider["openai"]["p50_ms"] == 300.0


def test_record_model_attempt_supports_evaluation_source(
    isolated_usage_database,
):
    attempt = usage_analytics_store.record_model_attempt(
        generation_id="evaluation-generation",
        model_id="gemini-3.8-flash",
        source="evaluation_lab",
    )

    assert attempt["source"] == "evaluation_lab"
    assert usage_analytics_store.list_all_model_attempts() == []


def test_record_model_attempt_rejects_unknown_source(
    isolated_usage_database,
):
    with pytest.raises(ValueError, match="Unsupported model attempt source"):
        usage_analytics_store.record_model_attempt(
            generation_id="generation-invalid-source",
            model_id="gemini-3.8-flash",
            source="unknown",
        )


def test_playground_analytics_exclude_evaluation_attempts(
    isolated_usage_database,
):
    usage_analytics_store.record_model_attempt(
        generation_id="playground-generation",
        model_id="gemini-3.8-flash",
        status="success",
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
        duration_ms=1000,
    )

    usage_analytics_store.record_model_attempt(
        generation_id="evaluation-generation",
        model_id="gemini-evaluation-model",
        attempt_number=1,
        status="timeout",
        duration_ms=20000,
        source="evaluation_lab",
    )

    usage_analytics_store.record_model_attempt(
        generation_id="evaluation-generation",
        model_id="gemini-evaluation-fallback",
        attempt_number=2,
        status="success",
        duration_ms=1500,
        source="evaluation_lab",
    )

    paginated = usage_analytics_store.list_model_attempts()
    all_attempts = usage_analytics_store.list_all_model_attempts()
    summary = usage_analytics_store.get_usage_summary()
    models = usage_analytics_store.get_usage_by_model()
    daily = usage_analytics_store.get_daily_usage()
    providers = usage_analytics_store.get_provider_performance()
    reliability = usage_analytics_store.get_model_reliability_trends()
    fallbacks = usage_analytics_store.get_fallback_trends()
    latency = usage_analytics_store.get_latency_percentiles()

    assert paginated["total"] == 1
    assert len(paginated["attempts"]) == 1
    assert len(all_attempts) == 1
    assert all_attempts[0]["source"] == "playground"

    assert summary["total_generations"] == 1
    assert summary["total_attempts"] == 1
    assert summary["total_tokens"] == 30

    assert len(models) == 1
    assert models[0]["model_id"] == "gemini-3.8-flash"

    assert len(daily) == 1
    assert daily[0]["total_attempts"] == 1

    assert len(providers) == 1
    assert providers[0]["total_attempts"] == 1

    assert len(reliability) == 1
    assert reliability[0]["model_id"] == "gemini-3.8-flash"

    assert len(fallbacks) == 1
    assert fallbacks[0]["total_generations"] == 1
    assert fallbacks[0]["fallback_attempted_generations"] == 0

    assert latency["overall"]["sample_count"] == 1
    assert latency["overall"]["p50_ms"] == 1000


def test_initialize_usage_database_migrates_legacy_attempts(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "legacy_usage_analytics.db"
    connection = sqlite3.connect(database_path)

    try:
        connection.execute(
            """
            CREATE TABLE playground_model_attempts (
                id TEXT PRIMARY KEY,
                generation_id TEXT NOT NULL,
                conversation_id TEXT,
                model_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                strategy TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                status TEXT NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                duration_ms REAL,
                estimated_cost_usd REAL,
                error_category TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO playground_model_attempts (
                id, generation_id, model_id, provider, strategy,
                attempt_number, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-attempt",
                "legacy-generation",
                "gemini-3.8-flash",
                "Gemini",
                "selected",
                1,
                "success",
                "2026-12-26T10:00:00+00:00",
            ),
        )
        connection.commit()
    finally:
        connection.close()

    def get_legacy_connection():
        legacy_connection = sqlite3.connect(database_path)
        legacy_connection.row_factory = sqlite3.Row
        return legacy_connection

    monkeypatch.setattr(
        usage_analytics_store,
        "get_database_connection",
        get_legacy_connection,
    )

    usage_analytics_store.initialize_usage_database()

    connection = get_legacy_connection()
    try:
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(playground_model_attempts)"
            ).fetchall()
        }
        row = connection.execute(
            """
            SELECT id, source
            FROM playground_model_attempts
            WHERE id = ?
            """,
            ("legacy-attempt",),
        ).fetchone()
    finally:
        connection.close()

    assert "source" in columns
    assert row["id"] == "legacy-attempt"
    assert row["source"] == "playground"

import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any

from app.services.execution_store import get_database_connection


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

def _build_date_filter(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Build a parameterised, inclusive UTC calendar-date filter."""

    def parse_date(value: date | str | None) -> date | None:
        if value is None:
            return None

        if isinstance(value, datetime):
            raise ValueError("Date filters must not contain a time.")

        if isinstance(value, date):
            return value

        try:
            return date.fromisoformat(value)
        except (TypeError, ValueError):
            raise ValueError("Date filters must use YYYY-MM-DD format.")

    start = parse_date(start_date)
    end = parse_date(end_date)

    if start is not None and end is not None and start > end:
        raise ValueError("Start date cannot be after end date.")

    conditions = []
    parameters = []

    if start is not None:
        start_boundary = datetime.combine(
            start,
            datetime.min.time(),
            tzinfo=timezone.utc,
        )
        conditions.append("created_at >= ?")
        parameters.append(start_boundary.isoformat())

    if end is not None:
        end_boundary = datetime.combine(
            end + timedelta(days=1),
            datetime.min.time(),
            tzinfo=timezone.utc,
        )
        conditions.append("created_at < ?")
        parameters.append(end_boundary.isoformat())

    return " AND ".join(conditions), tuple(parameters)


def initialize_usage_database() -> None:
    """Create persistent AI Playground model-attempt analytics."""

    connection = get_database_connection()

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS playground_model_attempts (
                id TEXT PRIMARY KEY,
                generation_id TEXT NOT NULL,
                conversation_id TEXT,
                model_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                strategy TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'playground',
                attempt_number INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('success', 'failed', 'timeout')
                ),
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                duration_ms REAL,
                estimated_cost_usd REAL,
                error_category TEXT,
                created_at TEXT NOT NULL,

                CHECK (attempt_number >= 1),
                CHECK (input_tokens IS NULL OR input_tokens >= 0),
                CHECK (output_tokens IS NULL OR output_tokens >= 0),
                CHECK (total_tokens IS NULL OR total_tokens >= 0),
                CHECK (duration_ms IS NULL OR duration_ms >= 0),
                CHECK (
                    estimated_cost_usd IS NULL
                    OR estimated_cost_usd >= 0
                )
            )
            """
        )

        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(playground_model_attempts)"
            ).fetchall()
        }

        if "source" not in columns:
            connection.execute(
                """
                ALTER TABLE playground_model_attempts
                ADD COLUMN source TEXT NOT NULL DEFAULT 'playground'
                """
            )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_playground_attempts_source_created
            ON playground_model_attempts(source, created_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_playground_attempts_generation
            ON playground_model_attempts(generation_id, attempt_number)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_playground_attempts_created
            ON playground_model_attempts(created_at)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_playground_attempts_model
            ON playground_model_attempts(model_id, created_at)
            """
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def record_model_attempt(
    generation_id: str,
    model_id: str,
    provider: str = "Gemini",
    strategy: str = "automatic_fallback",
    attempt_number: int = 1,
    status: str = "success",
    conversation_id: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    duration_ms: float | None = None,
    estimated_cost_usd: float | None = None,
    error_category: str | None = None,
    source: str = "playground",
) -> dict[str, Any]:
    """Persist one individual model attempt."""

    if status not in {"success", "failed", "timeout"}:
        raise ValueError("Unsupported model attempt status.")

    if source not in {"playground", "evaluation_lab"}:
        raise ValueError("Unsupported model attempt source.")

    if attempt_number < 1:
        raise ValueError("Attempt number must be at least one.")

    token_values = (input_tokens, output_tokens, total_tokens)

    if any(value is not None and value < 0 for value in token_values):
        raise ValueError("Token counts cannot be negative.")

    if duration_ms is not None and duration_ms < 0:
        raise ValueError("Duration cannot be negative.")

    if estimated_cost_usd is not None and estimated_cost_usd < 0:
        raise ValueError("Estimated cost cannot be negative.")

    attempt = {
        "id": str(uuid.uuid4()),
        "generation_id": generation_id,
        "conversation_id": conversation_id,
        "model_id": model_id,
        "provider": provider,
        "strategy": strategy,
        "source": source,
        "attempt_number": attempt_number,
        "status": status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "duration_ms": duration_ms,
        "estimated_cost_usd": estimated_cost_usd,
        "error_category": error_category,
        "created_at": _now(),
    }

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO playground_model_attempts (
                id,
                generation_id,
                conversation_id,
                model_id,
                provider,
                strategy,
                source,
                attempt_number,
                status,
                input_tokens,
                output_tokens,
                total_tokens,
                duration_ms,
                estimated_cost_usd,
                error_category,
                created_at
            )
            VALUES (
                :id,
                :generation_id,
                :conversation_id,
                :model_id,
                :provider,
                :strategy,
                :source,
                :attempt_number,
                :status,
                :input_tokens,
                :output_tokens,
                :total_tokens,
                :duration_ms,
                :estimated_cost_usd,
                :error_category,
                :created_at
            )
            """,
            attempt,
        )

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return attempt


def list_model_attempts(
    limit: int = 100,
    offset: int = 0,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> dict[str, Any]:
    """Return paginated model-attempt records within an optional date range."""

    if not 1 <= limit <= 500:
        raise ValueError("Limit must be between 1 and 500.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        total = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM playground_model_attempts
            {where_clause}
            """,
            date_parameters,
        ).fetchone()[0]

        rows = connection.execute(
            f"""
            SELECT *
            FROM playground_model_attempts
            {where_clause}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ? OFFSET ?
            """,
            (*date_parameters, limit, offset),
        ).fetchall()

        return {
            "attempts": [dict(row) for row in rows],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    finally:
        connection.close()

def list_all_model_attempts(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> list[dict[str, Any]]:
    """Return every model-attempt record within an optional date range."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT *
            FROM playground_model_attempts
            {where_clause}
            ORDER BY created_at DESC, rowid DESC
            """,
            date_parameters,
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()

def get_usage_summary(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> dict[str, Any]:
    """Return aggregate usage, generation outcomes, and cost metrics."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        row = connection.execute(
            f"""
            WITH filtered_attempts AS (
                SELECT *
                FROM playground_model_attempts
                {where_clause}
            ),
            generation_stats AS (
                SELECT
                    current.generation_id,
                    COUNT(*) AS attempt_count,
                    MAX(
                        CASE WHEN current.status = 'success'
                        THEN 1 ELSE 0 END
                    ) AS has_success,
                    MAX(
                        CASE
                            WHEN current.status = 'success'
                            AND EXISTS (
                                SELECT 1
                                FROM filtered_attempts AS previous
                                WHERE previous.generation_id =
                                    current.generation_id
                                  AND previous.attempt_number <
                                    current.attempt_number
                                  AND previous.status IN ('failed', 'timeout')
                            )
                            THEN 1
                            ELSE 0
                        END
                    ) AS fallback_recovered
                FROM filtered_attempts AS current
                GROUP BY current.generation_id
            )
            SELECT
                COUNT(DISTINCT generation_id) AS total_generations,
                COUNT(*) AS total_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                    0
                ) AS successful_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END),
                    0
                ) AS failed_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END),
                    0
                ) AS timeout_attempts,
                COALESCE(
                    (SELECT SUM(has_success) FROM generation_stats),
                    0
                ) AS successful_generations,
                COALESCE(
                    (SELECT SUM(
                        CASE WHEN has_success = 0 THEN 1 ELSE 0 END
                    ) FROM generation_stats),
                    0
                ) AS failed_generations,
                COALESCE(
                    (SELECT SUM(
                        CASE WHEN attempt_count > 1 THEN 1 ELSE 0 END
                    ) FROM generation_stats),
                    0
                ) AS fallback_attempted_generations,
                COALESCE(
                    (SELECT SUM(fallback_recovered) FROM generation_stats),
                    0
                ) AS fallback_recovered_generations,
                SUM(input_tokens) AS input_tokens,
                SUM(output_tokens) AS output_tokens,
                SUM(total_tokens) AS total_tokens,
                AVG(duration_ms) AS average_duration_ms,
                SUM(estimated_cost_usd) AS estimated_cost_usd,
                COUNT(estimated_cost_usd) AS priced_attempts
            FROM filtered_attempts
            """,
            date_parameters,
        ).fetchone()

        return dict(row)

    finally:
        connection.close()

def get_usage_by_model(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> list[dict[str, Any]]:
    """Return model usage metrics within an optional date range."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT
                model_id,
                provider,
                COUNT(*) AS total_attempts,
                COUNT(DISTINCT generation_id) AS total_generations,
                COALESCE(
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                    0
                ) AS successful_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END),
                    0
                ) AS failed_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END),
                    0
                ) AS timeout_attempts,
                SUM(input_tokens) AS input_tokens,
                SUM(output_tokens) AS output_tokens,
                SUM(total_tokens) AS total_tokens,
                AVG(duration_ms) AS average_duration_ms,
                SUM(estimated_cost_usd) AS estimated_cost_usd,
                COUNT(estimated_cost_usd) AS priced_attempts
            FROM playground_model_attempts
            {where_clause}
            GROUP BY model_id, provider
            ORDER BY total_attempts DESC, model_id ASC
            """,
            date_parameters,
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


def get_daily_usage(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> list[dict[str, Any]]:
    """Return daily usage metrics within an optional date range."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT
                substr(created_at, 1, 10) AS usage_date,
                COUNT(*) AS total_attempts,
                COUNT(DISTINCT generation_id) AS total_generations,
                COALESCE(
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END),
                    0
                ) AS successful_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END),
                    0
                ) AS failed_attempts,
                COALESCE(
                    SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END),
                    0
                ) AS timeout_attempts,
                SUM(input_tokens) AS input_tokens,
                SUM(output_tokens) AS output_tokens,
                SUM(total_tokens) AS total_tokens,
                SUM(estimated_cost_usd) AS estimated_cost_usd,
                COUNT(estimated_cost_usd) AS priced_attempts
            FROM playground_model_attempts
            {where_clause}
            GROUP BY substr(created_at, 1, 10)
            ORDER BY usage_date ASC
            """,
            date_parameters,
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()
def get_provider_performance(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> list[dict[str, Any]]:
    """Return attempt-level performance metrics grouped by provider."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT
                provider,
                COUNT(*) AS total_attempts,
                COUNT(DISTINCT generation_id) AS total_generations,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                    AS successful_attempts,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)
                    AS failed_attempts,
                SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END)
                    AS timeout_attempts,
                ROUND(
                    100.0 * SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                    / NULLIF(COUNT(*), 0),
                    2
                ) AS success_rate_pct,
                AVG(duration_ms) AS average_duration_ms,
                SUM(input_tokens) AS input_tokens,
                SUM(output_tokens) AS output_tokens,
                SUM(total_tokens) AS total_tokens,
                SUM(estimated_cost_usd) AS estimated_cost_usd,
                COUNT(estimated_cost_usd) AS priced_attempts
            FROM playground_model_attempts
            {where_clause}
            GROUP BY provider
            ORDER BY total_attempts DESC, provider ASC
            """,
            date_parameters,
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()
def get_model_reliability_trends(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> list[dict[str, Any]]:
    """Return daily attempt reliability grouped by model and provider."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT
                substr(created_at, 1, 10) AS usage_date,
                model_id,
                provider,
                COUNT(*) AS total_attempts,
                COUNT(DISTINCT generation_id) AS total_generations,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                    AS successful_attempts,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)
                    AS failed_attempts,
                SUM(CASE WHEN status = 'timeout' THEN 1 ELSE 0 END)
                    AS timeout_attempts,
                ROUND(
                    100.0 * SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END)
                    / NULLIF(COUNT(*), 0),
                    2
                ) AS success_rate_pct,
                ROUND(
                    100.0 * SUM(CASE WHEN status IN ('failed', 'timeout')
                        THEN 1 ELSE 0 END)
                    / NULLIF(COUNT(*), 0),
                    2
                ) AS failure_rate_pct
            FROM playground_model_attempts
            {where_clause}
            GROUP BY substr(created_at, 1, 10), model_id, provider
            ORDER BY usage_date ASC, provider ASC, model_id ASC
            """,
            date_parameters,
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()

def get_fallback_trends(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> list[dict[str, Any]]:
    """Return daily generation-level fallback and recovery metrics."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_clause = (
        "WHERE source = 'playground'"
        + (f" AND ({date_filter})" if date_filter else "")
    )
    connection = get_database_connection()

    try:
        rows = connection.execute(
            f"""
            WITH filtered_attempts AS (
                SELECT
                    generation_id,
                    attempt_number,
                    status,
                    substr(created_at, 1, 10) AS usage_date
                FROM playground_model_attempts
                {where_clause}
            ),
            generation_stats AS (
                SELECT
                    current.generation_id,
                    MIN(current.usage_date) AS usage_date,
                    COUNT(*) AS total_attempts,
                    CASE WHEN COUNT(*) > 1 THEN 1 ELSE 0 END
                        AS fallback_attempted,
                    CASE WHEN EXISTS (
                        SELECT 1
                        FROM filtered_attempts AS earlier
                        JOIN filtered_attempts AS later
                            ON later.generation_id = earlier.generation_id
                        WHERE earlier.generation_id = current.generation_id
                            AND earlier.status IN ('failed', 'timeout')
                            AND later.status = 'success'
                            AND later.attempt_number > earlier.attempt_number
                    ) THEN 1 ELSE 0 END AS fallback_recovered
                FROM filtered_attempts AS current
                GROUP BY current.generation_id
            )
            SELECT
                usage_date,
                COUNT(*) AS total_generations,
                SUM(fallback_attempted) AS fallback_attempted_generations,
                SUM(fallback_recovered) AS fallback_recovered_generations,
                ROUND(
                    100.0 * SUM(fallback_recovered)
                    / NULLIF(SUM(fallback_attempted), 0),
                    2
                ) AS fallback_recovery_rate_pct
            FROM generation_stats
            GROUP BY usage_date
            ORDER BY usage_date ASC
            """,
            date_parameters,
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()

def get_latency_percentiles(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
) -> dict[str, Any]:
    """Return nearest-rank latency percentiles from individual attempts."""

    date_filter, date_parameters = _build_date_filter(
        start_date=start_date,
        end_date=end_date,
    )
    where_conditions = [
        "source = 'playground'",
        "duration_ms IS NOT NULL",
    ]
    if date_filter:
        where_conditions.append(date_filter)
    where_clause = "WHERE " + " AND ".join(where_conditions)
    connection = get_database_connection()

    def calculate_percentiles(values: list[float]) -> dict[str, Any]:
        sorted_values = sorted(values)
        sample_count = len(sorted_values)

        if not sample_count:
            return {
                "sample_count": 0,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
            }

        def nearest_rank(percentile: int) -> float:
            index = (percentile * sample_count + 99) // 100 - 1
            return sorted_values[index]

        return {
            "sample_count": sample_count,
            "p50_ms": nearest_rank(50),
            "p95_ms": nearest_rank(95),
            "p99_ms": nearest_rank(99),
        }

    try:
        rows = connection.execute(
            f"""
            SELECT provider, duration_ms
            FROM playground_model_attempts
            {where_clause}
            ORDER BY provider ASC, duration_ms ASC
            """,
            date_parameters,
        ).fetchall()

        overall_values = [float(row["duration_ms"]) for row in rows]
        provider_values: dict[str, list[float]] = {}

        for row in rows:
            provider_values.setdefault(row["provider"], []).append(
                float(row["duration_ms"])
            )

        return {
            "overall": calculate_percentiles(overall_values),
            "by_provider": [
                {
                    "provider": provider,
                    **calculate_percentiles(values),
                }
                for provider, values in sorted(provider_values.items())
            ],
        }

    finally:
        connection.close()
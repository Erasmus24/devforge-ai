import csv
import io
import logging
from datetime import date

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel

from app.services import usage_analytics_store


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/ai-studio/analytics",
    tags=["AI Studio Analytics"],
)
def _validate_date_range(
    start_date: date | None,
    end_date: date | None,
) -> None:
    """Reject date ranges where the start is after the end."""

    if start_date is not None and end_date is not None:
        if start_date > end_date:
            raise HTTPException(
                status_code=422,
                detail="start_date cannot be after end_date.",
            )


class UsageSummaryResponse(BaseModel):
    total_generations: int
    successful_generations: int
    failed_generations: int
    fallback_attempted_generations: int
    fallback_recovered_generations: int
    total_attempts: int
    successful_attempts: int
    failed_attempts: int
    timeout_attempts: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    average_duration_ms: float | None = None
    estimated_cost_usd: float | None = None
    priced_attempts: int


class UsageModelResponse(BaseModel):
    model_id: str
    provider: str
    total_attempts: int
    total_generations: int
    successful_attempts: int
    failed_attempts: int
    timeout_attempts: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    average_duration_ms: float | None = None
    estimated_cost_usd: float | None = None
    priced_attempts: int


class DailyUsageResponse(BaseModel):
    usage_date: str
    total_attempts: int
    total_generations: int
    successful_attempts: int
    failed_attempts: int
    timeout_attempts: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    priced_attempts: int



class UsageAttemptResponse(BaseModel):
    id: str | int
    generation_id: str
    conversation_id: str | None = None
    model_id: str
    provider: str
    strategy: str
    attempt_number: int
    status: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    duration_ms: float | None = None
    estimated_cost_usd: float | None = None
    error_category: str | None = None
    created_at: str


class UsageHistoryResponse(BaseModel):
    attempts: list[UsageAttemptResponse]
    total: int
    limit: int
    offset: int

class ProviderPerformanceResponse(BaseModel):
    provider: str
    total_attempts: int
    total_generations: int
    successful_attempts: int
    failed_attempts: int
    timeout_attempts: int
    success_rate_pct: float | None = None
    average_duration_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    priced_attempts: int

class ModelReliabilityResponse(BaseModel):
    usage_date: str
    model_id: str
    provider: str
    total_attempts: int
    total_generations: int
    successful_attempts: int
    failed_attempts: int
    timeout_attempts: int
    success_rate_pct: float | None = None
    failure_rate_pct: float | None = None

class FallbackTrendResponse(BaseModel):
    usage_date: str
    total_generations: int
    fallback_attempted_generations: int
    fallback_recovered_generations: int
    fallback_recovery_rate_pct: float | None = None

class LatencyPercentileStats(BaseModel):
    sample_count: int
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None

class ProviderLatencyPercentileResponse(LatencyPercentileStats):
    provider: str

class LatencyPercentileResponse(BaseModel):
    overall: LatencyPercentileStats
    by_provider: list[ProviderLatencyPercentileResponse]
@router.get("/summary", response_model=UsageSummaryResponse)
async def get_ai_studio_usage_summary(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return aggregate AI Studio generation and usage metrics."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_usage_summary()

        return usage_analytics_store.get_usage_summary(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio usage summary.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio usage summary.",
        )


@router.get("/models", response_model=list[UsageModelResponse])
async def get_ai_studio_model_usage(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return usage metrics grouped by model."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_usage_by_model()

        return usage_analytics_store.get_usage_by_model(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio model usage.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio model usage.",
        )


@router.get("/daily", response_model=list[DailyUsageResponse])
async def get_ai_studio_daily_usage(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return daily AI Studio usage metrics."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_daily_usage()

        return usage_analytics_store.get_daily_usage(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio daily usage.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio daily usage.",
        )

@router.get("/history", response_model=UsageHistoryResponse)
async def get_ai_studio_usage_history(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return paginated model-generation attempts within an optional date range."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.list_model_attempts(
                limit=limit,
                offset=offset,
            )

        return usage_analytics_store.list_model_attempts(
            limit=limit,
            offset=offset,
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio usage history.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio usage history.",
        )




@router.get("/export.csv")
async def export_ai_studio_usage_history(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Export all model-generation attempts as a date-filtered CSV file."""

    _validate_date_range(start_date, end_date)

    try:
        attempts = usage_analytics_store.list_all_model_attempts(
            start_date=start_date,
            end_date=end_date,
        )

        fieldnames = [
            "id",
            "created_at",
            "generation_id",
            "conversation_id",
            "model_id",
            "provider",
            "strategy",
            "attempt_number",
            "status",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "duration_ms",
            "estimated_cost_usd",
            "error_category",
        ]

        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(attempts)

        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": (
                    'attachment; filename="devforge-ai-studio-usage.csv"'
                ),
            },
        )

    except Exception:
        logger.exception("Failed to export AI Studio usage history.")
        raise HTTPException(
            status_code=500,
            detail="Unable to export AI Studio usage history.",
        )

@router.get("/providers", response_model=list[ProviderPerformanceResponse])
async def get_ai_studio_provider_performance(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return attempt-level performance metrics grouped by provider."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_provider_performance()

        return usage_analytics_store.get_provider_performance(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio provider performance.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio provider performance.",
        )


@router.get("/reliability", response_model=list[ModelReliabilityResponse])
async def get_ai_studio_model_reliability(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return daily reliability metrics grouped by model and provider."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_model_reliability_trends()

        return usage_analytics_store.get_model_reliability_trends(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio model reliability.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio model reliability.",
        )


@router.get("/fallbacks", response_model=list[FallbackTrendResponse])
async def get_ai_studio_fallback_trends(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return daily generation-level fallback and recovery metrics."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_fallback_trends()

        return usage_analytics_store.get_fallback_trends(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio fallback trends.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio fallback trends.",
        )


@router.get("/latency", response_model=LatencyPercentileResponse)
async def get_ai_studio_latency_percentiles(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
):
    """Return overall and provider-level latency percentiles."""

    _validate_date_range(start_date, end_date)

    try:
        if start_date is None and end_date is None:
            return usage_analytics_store.get_latency_percentiles()

        return usage_analytics_store.get_latency_percentiles(
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Failed to retrieve AI Studio latency percentiles.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve AI Studio latency percentiles.",
        )

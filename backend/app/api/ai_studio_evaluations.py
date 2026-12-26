import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from app.api.ai import _persist_playground_attempts
from app.services.ai_studio_evaluation_store import (
    complete_evaluation_run,
    create_evaluation_run,
    get_evaluation_run,
    list_evaluation_runs,
    record_evaluation_result,
)
from app.services.llm_service import generate_playground_response
from app.services.model_catalogue_service import get_selectable_model_ids


router = APIRouter(
    prefix="/api/ai-studio/evaluations",
    tags=["AI Studio Evaluations"],
)

logger = logging.getLogger(__name__)


class EvaluationTestCase(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=1, max_length=12000)
    required_phrases: list[str] = Field(
        default_factory=list,
        max_length=20,
    )
    reference_answer: str | None = Field(
        default=None,
        max_length=12000,
    )

    @field_validator("id", "name", "prompt")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value

    @field_validator("required_phrases")
    @classmethod
    def validate_required_phrases(cls, phrases: list[str]) -> list[str]:
        normalized = [phrase.strip() for phrase in phrases]
        if any(not phrase for phrase in normalized):
            raise ValueError("Required phrases cannot be blank.")
        seen: set[str] = set()
        for phrase in normalized:
            key = phrase.casefold()
            if key in seen:
                raise ValueError("Required phrases must be unique (case-insensitive).")
            seen.add(key)
        return normalized

    @field_validator("reference_answer")
    @classmethod
    def validate_reference_answer(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Reference answer cannot be blank.")
        return value


class EvaluationRunRequest(BaseModel):
    name: str = Field(default="Evaluation run", min_length=1, max_length=120)
    model_ids: list[str] = Field(min_length=2, max_length=3)
    test_cases: list[EvaluationTestCase] = Field(
        min_length=1,
        max_length=5,
    )
    system_instruction: str | None = Field(
        default=None,
        max_length=4000,
    )
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_output_tokens: int = Field(default=2048, ge=1, le=8192)

    @field_validator("name")
    @classmethod
    def validate_run_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Run name cannot be blank.")
        return value

    @field_validator("model_ids")
    @classmethod
    def validate_model_ids(cls, model_ids: list[str]) -> list[str]:
        normalized = [model_id.strip() for model_id in model_ids]
        if any(not model_id for model_id in normalized):
            raise ValueError("Model IDs cannot be blank.")
        return normalized

    @field_validator("system_instruction")
    @classmethod
    def validate_system_instruction(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("System instruction cannot be blank.")
        return value


def _sum_attempt_value(
    attempts: list[dict[str, Any]],
    field: str,
) -> int | float | None:
    values = [
        attempt[field]
        for attempt in attempts
        if attempt.get(field) is not None
    ]

    return sum(values) if values else None


def _score_response(
    response: str,
    required_phrases: list[str],
) -> tuple[float | None, bool | None, list[str], list[str]]:
    if not required_phrases:
        return None, None, [], []

    normalized_response = response.casefold()

    matched = [
        phrase
        for phrase in required_phrases
        if phrase.casefold() in normalized_response
    ]

    missing = [
        phrase
        for phrase in required_phrases
        if phrase.casefold() not in normalized_response
    ]

    score = round((len(matched) / len(required_phrases)) * 100, 2)

    return score, score >= 80, matched, missing


def _failure_category(error: Exception, attempts: list[dict[str, Any]]) -> str:
    if attempts:
        category = attempts[-1].get("error_category")
        if category:
            return str(category)

        if attempts[-1].get("status") == "timeout":
            return "timeout"

    if isinstance(error, ValueError):
        return "configuration_error"

    return "generation_error"


@router.post("/runs")
async def create_evaluation_run_endpoint(
    request: EvaluationRunRequest,
):
    selectable_models = get_selectable_model_ids()

    if len(set(request.model_ids)) != len(request.model_ids):
        raise HTTPException(
            status_code=422,
            detail="Each model can only be selected once.",
        )

    unavailable_models = [
        model_id
        for model_id in request.model_ids
        if model_id not in selectable_models
    ]

    if unavailable_models:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "One or more selected models are unavailable.",
                "models": unavailable_models,
            },
        )

    case_ids = [case.id for case in request.test_cases]

    if len(set(case_ids)) != len(case_ids):
        raise HTTPException(
            status_code=422,
            detail="Each test case must have a unique ID.",
        )

    for case in request.test_cases:
        if any(not phrase.strip() for phrase in case.required_phrases):
            raise HTTPException(
                status_code=422,
                detail="Required phrases cannot be blank.",
            )

    test_cases = [
        case.model_dump()
        for case in request.test_cases
    ]

    settings = {
        "system_instruction": request.system_instruction,
        "temperature": request.temperature,
        "max_output_tokens": request.max_output_tokens,
        "scoring": "case_insensitive_required_phrase_match",
        "pass_threshold": 80,
        "execution": "sequential",
        "automatic_fallback": False,
    }

    run = create_evaluation_run(
        name=request.name,
        selected_models=request.model_ids,
        test_cases=test_cases,
        settings=settings,
    )

    total_results = len(request.test_cases) * len(request.model_ids)
    failed_results = 0

    try:
        # Keep calls sequential to reduce rate-limit pressure.
        for case in request.test_cases:
            for model_id in request.model_ids:
                attempts = []
                generation_id = None

                try:
                    result = await generate_playground_response(
                        prompt=case.prompt,
                        system_instruction=request.system_instruction,
                        temperature=request.temperature,
                        max_output_tokens=request.max_output_tokens,
                        model_id=model_id,
                    )
                except Exception as error:
                    attempts = getattr(
                        error,
                        "playground_attempts",
                        attempts,
                    )
                    generation_id = getattr(
                        error,
                        "playground_generation_id",
                        generation_id,
                    )

                    _persist_playground_attempts(
                        generation_id=generation_id,
                        attempts=attempts,
                        strategy="selected",
                        source="evaluation_lab",
                    )

                    category = _failure_category(error, attempts)
                    result_status = (
                        "timeout"
                        if category == "timeout"
                        or any(
                            attempt.get("status") == "timeout"
                            for attempt in attempts
                        )
                        else "failed"
                    )

                    provider_code = getattr(error, "code", None)

                    logger.warning(
                        "Evaluation failed for case %s and model %s: "
                        "category=%s exception_type=%s provider_code=%s",
                        case.id,
                        model_id,
                        category,
                        type(error).__name__,
                        provider_code,
                    )

                    record_evaluation_result(
                        run_id=run["id"],
                        case_id=case.id,
                        case_name=case.name,
                        model_id=model_id,
                        status=result_status,
                        reference_answer=case.reference_answer,
                        generation_id=generation_id,
                        input_tokens=_sum_attempt_value(
                            attempts, "input_tokens"
                        ),
                        output_tokens=_sum_attempt_value(
                            attempts, "output_tokens"
                        ),
                        total_tokens=_sum_attempt_value(
                            attempts, "total_tokens"
                        ),
                        duration_ms=_sum_attempt_value(
                            attempts, "duration_ms"
                        ),
                        error_category=category,
                    )

                    failed_results += 1
                    continue

                attempts = result.get("attempts", [])
                generation_id = result.get("generation_id")

                _persist_playground_attempts(
                    generation_id=generation_id,
                    attempts=attempts,
                    strategy="selected",
                    source="evaluation_lab",
                )

                answer = result["answer"]

                score, passed, matched, missing = _score_response(
                    answer,
                    case.required_phrases,
                )

                record_evaluation_result(
                    run_id=run["id"],
                    case_id=case.id,
                    case_name=case.name,
                    model_id=model_id,
                    status="success",
                    response=answer,
                    score=score,
                    passed=passed,
                    matched_phrases=matched,
                    missing_phrases=missing,
                    reference_answer=case.reference_answer,
                    generation_id=generation_id,
                    input_tokens=_sum_attempt_value(
                        attempts, "input_tokens"
                    ),
                    output_tokens=_sum_attempt_value(
                        attempts, "output_tokens"
                    ),
                    total_tokens=_sum_attempt_value(
                        attempts, "total_tokens"
                    ),
                    duration_ms=_sum_attempt_value(
                        attempts, "duration_ms"
                    ),
                )

        if failed_results == 0:
            run_status = "completed"
        elif failed_results == total_results:
            run_status = "failed"
        else:
            run_status = "completed_with_errors"

        complete_evaluation_run(run["id"], run_status)

    except Exception:
        logger.exception(
            "Evaluation run %s could not be completed.",
            run["id"],
        )

        try:
            complete_evaluation_run(run["id"], "failed")
        except Exception:
            logger.exception(
                "Could not update failed evaluation run %s.",
                run["id"],
            )

        raise HTTPException(
            status_code=500,
            detail="The evaluation run could not be completed.",
        )

    saved_run = get_evaluation_run(run["id"])

    if saved_run is None:
        raise HTTPException(
            status_code=500,
            detail="The evaluation run was saved but could not be retrieved.",
        )

    return saved_run


@router.get("/runs")
def get_evaluation_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    return {
        "items": list_evaluation_runs(limit=limit, offset=offset),
        "limit": limit,
        "offset": offset,
    }


@router.get("/runs/{run_id}")
def get_evaluation_run_endpoint(run_id: str):
    run = get_evaluation_run(run_id)

    if run is None:
        raise HTTPException(
            status_code=404,
            detail="Evaluation run not found.",
        )

    return run
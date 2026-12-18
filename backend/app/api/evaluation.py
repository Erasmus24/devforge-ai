
import asyncio

from fastapi import APIRouter, HTTPException, Query

from app.evaluation.service import run_coding_evaluations
from app.evaluation.code_evaluation_service import (
    run_code_correctness_evaluations,
)
from app.evaluation.store import (
    save_evaluation_results,
    list_evaluation_results,
    get_evaluation_analytics,
    save_code_evaluation_run,
    list_code_evaluation_runs,
    get_code_evaluation_run,
    get_code_evaluation_analytics,
)


router = APIRouter(
    prefix="/api/evaluation",
    tags=["Agent Evaluation"],
)

CODE_EVALUATION_TIMEOUT_SECONDS = 180


@router.post("/coding")
async def evaluate_coding_agent():
    """
    Run marker-based Coding Agent evaluations and persist results.
    """

    try:
        results = await run_coding_evaluations()

        save_evaluation_results(results)

        total_cases = len(results)

        passed_cases = sum(
            1 for result in results if result.passed
        )

        average_score = (
            sum(result.score for result in results) / total_cases
            if total_cases else 0
        )

        return {
            "agent": "coding",
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "failed_cases": total_cases - passed_cases,
            "average_score": round(average_score, 2),
            "results": [
                result.model_dump()
                for result in results
            ],
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent evaluation failed: {str(error)}",
        ) from error


@router.post("/code-correctness")
async def evaluate_code_correctness():
    """
    Run executable Python code correctness evaluations,
    execute generated tests in Docker, and persist the run.
    """

    try:
        results = await asyncio.wait_for(
            run_code_correctness_evaluations(),
            timeout=CODE_EVALUATION_TIMEOUT_SECONDS,
        )

        # Persist the complete evaluation run and its case results.
        saved_run = save_code_evaluation_run(results)

        total_cases = len(results)

        passed_cases = sum(
            1 for result in results if result.passed
        )

        failed_cases = total_cases - passed_cases

        pass_rate = (
            (passed_cases / total_cases) * 100
            if total_cases else 0
        )

        return {
            "evaluation_type": "executable_code_correctness",
            "agent": "coding",
            "execution_environment": "Docker",
            "run_id": saved_run["run_id"],
            "created_at": saved_run["created_at"],
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "failed_cases": failed_cases,
            "pass_rate": round(pass_rate, 2),
            "results": [
                result.model_dump()
                for result in results
            ],
        }

    except asyncio.TimeoutError as error:
        raise HTTPException(
            status_code=504,
            detail=(
                "Code correctness evaluation exceeded "
                f"{CODE_EVALUATION_TIMEOUT_SECONDS} seconds. "
                "Please try again later."
            ),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "Code correctness evaluation failed: "
                f"{str(error)}"
            ),
        ) from error


@router.get("/code-correctness/history")
async def get_code_correctness_history(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """
    Retrieve persisted executable code evaluation runs.
    """

    return list_code_evaluation_runs(
        limit=limit,
        offset=offset,
    )


@router.get("/code-correctness/history/{run_id}")
async def get_code_correctness_run(run_id: str):
    """
    Retrieve one executable evaluation run and its case results.
    """

    result = get_code_evaluation_run(run_id)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Code evaluation run '{run_id}' was not found.",
        )

    return result


@router.get("/code-correctness/analytics")
async def get_code_correctness_analytics():
    """
    Retrieve historical executable code evaluation analytics.
    """

    return get_code_evaluation_analytics()


@router.get("/history")
async def get_evaluation_history(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """
    Retrieve persisted marker-based evaluation history.
    """

    results = list_evaluation_results(
        limit=limit,
        offset=offset,
    )

    return {
        "total_returned": len(results),
        "limit": limit,
        "offset": offset,
        "results": results,
    }


@router.get("/analytics")
async def get_evaluation_analytics_endpoint(
    agent: str | None = None,
):
    """
    Retrieve marker-based evaluation performance analytics.
    """

    return get_evaluation_analytics(agent=agent)

from fastapi import APIRouter, HTTPException, Query

from app.evaluation.service import run_coding_evaluations
from app.evaluation.store import (
    save_evaluation_results,
    list_evaluation_results,
    get_evaluation_analytics,
)


router = APIRouter(
    prefix="/api/evaluation",
    tags=["Agent Evaluation"],
)


@router.post("/coding")
async def evaluate_coding_agent():
    """
    Run Coding Agent evaluations and persist results.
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


@router.get("/history")
async def get_evaluation_history(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """
    Retrieve persisted evaluation history.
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
    Retrieve evaluation performance analytics.
    """

    return get_evaluation_analytics(agent=agent)
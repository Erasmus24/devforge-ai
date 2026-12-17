
import pytest

from app.evaluation.models import EvaluationResult
from app.evaluation.store import (
    initialize_evaluation_database,
    save_evaluation_results,
    list_evaluation_results,
    get_evaluation_analytics,
)


def test_evaluation_results_are_saved_and_retrieved():

    initialize_evaluation_database()

    sample = EvaluationResult(
        case_id="store-test-001",
        agent="coding",
        score=100,
        passed=True,
        matched_behaviors=["def factorial", "return"],
        missing_behaviors=[],
        generated_response="def factorial(n): return 1",
    )

    save_evaluation_results([sample])

    results = list_evaluation_results(limit=100)

    saved = next(
        result
        for result in results
        if result["case_id"] == "store-test-001"
    )

    assert saved["score"] == 100
    assert saved["passed"] is True
    assert saved["matched_behaviors"] == [
        "def factorial",
        "return",
    ]


def test_evaluation_analytics_returns_valid_metrics():

    analytics = get_evaluation_analytics(
        agent="coding"
    )

    assert analytics["agent"] == "coding"
    assert analytics["total_evaluations"] >= 1
    assert analytics["average_score"] >= 0
    assert analytics["pass_rate"] >= 0

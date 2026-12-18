
from typing import Any

from app.evaluation.rag_evaluator import evaluate_retrieval
from app.evaluation.rag_grounding_evaluator import evaluate_grounding


def evaluate_rag_response(
    retrieved_chunks: list[dict[str, Any]],
    expected_sources: list[str],
    answer: str,
    expected_markers: list[str],
    minimum_relevant_results: int = 1,
    minimum_grounding_ratio: float = 0.8,
) -> dict[str, Any]:
    """
    Evaluate retrieval relevance and answer grounding.

    This combines two deterministic evaluation metrics.
    It does not independently verify factual correctness.
    """

    retrieval_result = evaluate_retrieval(
        retrieved_chunks=retrieved_chunks,
        expected_sources=expected_sources,
        minimum_relevant_results=minimum_relevant_results,
    )

    grounding_result = evaluate_grounding(
        answer=answer,
        expected_markers=expected_markers,
        minimum_match_ratio=minimum_grounding_ratio,
    )

    overall_passed = (
        retrieval_result["passed"]
        and grounding_result["passed"]
    )

    return {
        "passed": overall_passed,
        "retrieval": retrieval_result,
        "grounding": grounding_result,
    }

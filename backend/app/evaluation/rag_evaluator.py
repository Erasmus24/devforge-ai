
from typing import Any


def evaluate_retrieval(
    retrieved_chunks: list[dict[str, Any]],
    expected_sources: list[str],
    minimum_relevant_results: int = 1,
) -> dict[str, Any]:
    """
    Evaluate whether retrieval returned expected knowledge sources.

    Source matching is based on document metadata.
    """

    if minimum_relevant_results < 1:
        raise ValueError(
            "Minimum relevant results must be at least 1."
        )

    if not expected_sources:
        raise ValueError(
            "Expected sources cannot be empty."
        )

    retrieved_sources = {
        str((chunk.get("metadata") or {}).get("source", ""))
        for chunk in retrieved_chunks
    }

    expected_source_set = set(expected_sources)

    matched_sources = sorted(
        retrieved_sources.intersection(expected_source_set)
    )

    recall = (
        len(matched_sources) / len(expected_source_set)
    )

    passed = (
        len(matched_sources) >= minimum_relevant_results
    )

    return {
        "passed": passed,
        "expected_sources": sorted(expected_source_set),
        "retrieved_sources": sorted(retrieved_sources),
        "matched_sources": matched_sources,
        "relevant_results": len(matched_sources),
        "recall": round(recall, 4),
    }

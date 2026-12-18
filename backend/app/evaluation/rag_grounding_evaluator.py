
from typing import Any


def evaluate_grounding(
    answer: str,
    expected_markers: list[str],
    minimum_match_ratio: float = 0.8,
) -> dict[str, Any]:
    """
    Evaluate whether an answer contains expected knowledge markers.

    This is a deterministic marker-based evaluation.
    It does not independently verify factual correctness.
    """

    if not answer or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    if not expected_markers:
        raise ValueError("Expected markers cannot be empty.")

    if not 0 < minimum_match_ratio <= 1:
        raise ValueError(
            "Minimum match ratio must be greater than 0 "
            "and at most 1."
        )

    normalized_answer = answer.casefold()

    matched_markers = [
        marker
        for marker in expected_markers
        if marker.casefold() in normalized_answer
    ]

    missing_markers = [
        marker
        for marker in expected_markers
        if marker.casefold() not in normalized_answer
    ]

    match_ratio = (
        len(matched_markers) / len(expected_markers)
    )

    return {
        "passed": match_ratio >= minimum_match_ratio,
        "expected_markers": expected_markers,
        "matched_markers": matched_markers,
        "missing_markers": missing_markers,
        "match_ratio": round(match_ratio, 4),
    }

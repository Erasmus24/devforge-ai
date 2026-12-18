
import pytest

from app.evaluation.rag_grounding_evaluator import evaluate_grounding


def test_grounding_passes_when_all_markers_are_present():
    result = evaluate_grounding(
        answer=(
            "DevForge AI uses ChromaDB for vector storage "
            "and LangGraph to coordinate agents."
        ),
        expected_markers=[
            "ChromaDB",
            "LangGraph",
        ],
    )

    assert result["passed"] is True
    assert result["match_ratio"] == 1.0
    assert result["missing_markers"] == []


def test_grounding_fails_when_markers_are_missing():
    result = evaluate_grounding(
        answer="DevForge AI uses ChromaDB for vector storage.",
        expected_markers=[
            "ChromaDB",
            "LangGraph",
        ],
    )

    assert result["passed"] is False
    assert result["match_ratio"] == 0.5
    assert result["missing_markers"] == ["LangGraph"]


def test_grounding_is_case_insensitive():
    result = evaluate_grounding(
        answer="devforge ai uses chromadb.",
        expected_markers=["ChromaDB"],
    )

    assert result["passed"] is True


def test_grounding_respects_minimum_match_ratio():
    result = evaluate_grounding(
        answer="ChromaDB stores vector embeddings.",
        expected_markers=[
            "ChromaDB",
            "LangGraph",
            "Gemini",
        ],
        minimum_match_ratio=0.5,
    )

    assert result["passed"] is False
    assert result["match_ratio"] == 0.3333


def test_grounding_rejects_empty_answer():
    with pytest.raises(ValueError):
        evaluate_grounding(
            answer=" ",
            expected_markers=["ChromaDB"],
        )


def test_grounding_rejects_empty_markers():
    with pytest.raises(ValueError):
        evaluate_grounding(
            answer="DevForge AI uses ChromaDB.",
            expected_markers=[],
        )


def test_grounding_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        evaluate_grounding(
            answer="DevForge AI uses ChromaDB.",
            expected_markers=["ChromaDB"],
            minimum_match_ratio=0,
        )

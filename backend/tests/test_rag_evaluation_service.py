
import pytest

from app.evaluation.rag_evaluation_service import (
    evaluate_rag_response,
)


def test_rag_evaluation_passes_when_retrieval_and_grounding_pass():
    chunks = [
        {
            "content": "DevForge AI uses ChromaDB and LangGraph.",
            "metadata": {
                "source": "architecture-guide",
            },
        }
    ]

    result = evaluate_rag_response(
        retrieved_chunks=chunks,
        expected_sources=["architecture-guide"],
        answer=(
            "DevForge AI uses ChromaDB for vector storage "
            "and LangGraph for agent orchestration."
        ),
        expected_markers=["ChromaDB", "LangGraph"],
    )

    assert result["passed"] is True
    assert result["retrieval"]["passed"] is True
    assert result["grounding"]["passed"] is True


def test_rag_evaluation_fails_when_retrieval_fails():
    chunks = [
        {
            "content": "Unrelated documentation.",
            "metadata": {
                "source": "unrelated-guide",
            },
        }
    ]

    result = evaluate_rag_response(
        retrieved_chunks=chunks,
        expected_sources=["architecture-guide"],
        answer="DevForge AI uses ChromaDB and LangGraph.",
        expected_markers=["ChromaDB", "LangGraph"],
    )

    assert result["passed"] is False
    assert result["retrieval"]["passed"] is False
    assert result["grounding"]["passed"] is True


def test_rag_evaluation_fails_when_grounding_fails():
    chunks = [
        {
            "content": "DevForge AI uses ChromaDB.",
            "metadata": {
                "source": "architecture-guide",
            },
        }
    ]

    result = evaluate_rag_response(
        retrieved_chunks=chunks,
        expected_sources=["architecture-guide"],
        answer="DevForge AI uses ChromaDB.",
        expected_markers=["ChromaDB", "LangGraph"],
    )

    assert result["passed"] is False
    assert result["retrieval"]["passed"] is True
    assert result["grounding"]["passed"] is False


def test_rag_evaluation_respects_grounding_threshold():
    chunks = [
        {
            "content": "DevForge AI uses ChromaDB.",
            "metadata": {
                "source": "architecture-guide",
            },
        }
    ]

    result = evaluate_rag_response(
        retrieved_chunks=chunks,
        expected_sources=["architecture-guide"],
        answer="DevForge AI uses ChromaDB.",
        expected_markers=[
            "ChromaDB",
            "LangGraph",
            "Gemini",
        ],
        minimum_grounding_ratio=0.5,
    )

    assert result["passed"] is False
    assert result["grounding"]["match_ratio"] == 0.3333


def test_rag_evaluation_rejects_invalid_expected_sources():
    with pytest.raises(ValueError):
        evaluate_rag_response(
            retrieved_chunks=[],
            expected_sources=[],
            answer="DevForge AI uses ChromaDB.",
            expected_markers=["ChromaDB"],
        )


def test_rag_evaluation_rejects_empty_answer():
    with pytest.raises(ValueError):
        evaluate_rag_response(
            retrieved_chunks=[],
            expected_sources=["architecture-guide"],
            answer=" ",
            expected_markers=["ChromaDB"],
        )

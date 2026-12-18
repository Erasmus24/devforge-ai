
import pytest

from app.evaluation.rag_evaluator import evaluate_retrieval


def test_retrieval_passes_when_expected_sources_are_found():
    chunks = [
        {
            "content": "LangGraph coordinates agents.",
            "metadata": {"source": "architecture-guide"},
        },
        {
            "content": "Docker executes tests.",
            "metadata": {"source": "docker-guide"},
        },
    ]

    result = evaluate_retrieval(
        retrieved_chunks=chunks,
        expected_sources=[
            "architecture-guide",
            "docker-guide",
        ],
    )

    assert result["passed"] is True
    assert result["recall"] == 1.0
    assert result["relevant_results"] == 2


def test_retrieval_fails_when_no_expected_sources_are_found():
    chunks = [
        {
            "content": "Unrelated documentation.",
            "metadata": {"source": "unrelated-guide"},
        }
    ]

    result = evaluate_retrieval(
        retrieved_chunks=chunks,
        expected_sources=["architecture-guide"],
    )

    assert result["passed"] is False
    assert result["recall"] == 0.0
    assert result["matched_sources"] == []


def test_retrieval_calculates_partial_recall():
    chunks = [
        {
            "content": "LangGraph coordinates agents.",
            "metadata": {"source": "architecture-guide"},
        },
        {
            "content": "Unrelated information.",
            "metadata": {"source": "other-guide"},
        },
    ]

    result = evaluate_retrieval(
        retrieved_chunks=chunks,
        expected_sources=[
            "architecture-guide",
            "docker-guide",
        ],
    )

    assert result["passed"] is True
    assert result["recall"] == 0.5
    assert result["matched_sources"] == [
        "architecture-guide"
    ]


def test_retrieval_respects_minimum_relevant_results():
    chunks = [
        {
            "content": "LangGraph coordinates agents.",
            "metadata": {"source": "architecture-guide"},
        }
    ]

    result = evaluate_retrieval(
        retrieved_chunks=chunks,
        expected_sources=[
            "architecture-guide",
            "docker-guide",
        ],
        minimum_relevant_results=2,
    )

    assert result["passed"] is False


def test_retrieval_rejects_empty_expected_sources():
    with pytest.raises(ValueError):
        evaluate_retrieval(
            retrieved_chunks=[],
            expected_sources=[],
        )


def test_retrieval_rejects_invalid_minimum():
    with pytest.raises(ValueError):
        evaluate_retrieval(
            retrieved_chunks=[],
            expected_sources=["architecture-guide"],
            minimum_relevant_results=0,
        )


import asyncio

from app.agents import code_review_agent


def test_code_review_agent_uses_rag_generation(monkeypatch):
    captured = {}

    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        captured["prompt"] = prompt
        captured["n_results"] = n_results
        captured["system_instruction"] = system_instruction

        return {
            "answer": "The code contains an input validation issue.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        code_review_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        code_review_agent.run_code_review_agent(
            "Review this Python API endpoint."
        )
    )

    assert isinstance(result, str)

    assert result == (
        "The code contains an input validation issue."
    )

    assert captured["prompt"] == (
        "Review this Python API endpoint."
    )

    assert captured["n_results"] == 5

    assert "DevForge AI Code Review Agent" in (
        captured["system_instruction"]
    )


def test_code_review_agent_preserves_severity_classification(
    monkeypatch,
):
    captured = {}

    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        captured["system_instruction"] = system_instruction

        return {
            "answer": "Review completed.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        code_review_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    asyncio.run(
        code_review_agent.run_code_review_agent(
            "Review this code."
        )
    )

    instructions = captured["system_instruction"]

    assert "CRITICAL" in instructions
    assert "HIGH" in instructions
    assert "MEDIUM" in instructions
    assert "LOW" in instructions

    assert "SECURITY ASSESSMENT" in instructions
    assert "PERFORMANCE ASSESSMENT" in instructions


def test_code_review_agent_includes_knowledge_sources(
    monkeypatch,
):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "The architecture follows separation of concerns.",
            "sources": [
                {
                    "source": "architecture-standards",
                    "document_id": "architecture-002",
                    "distance": 0.18,
                }
            ],
            "retrieved_chunks": 1,
            "used_knowledge": True,
        }

    monkeypatch.setattr(
        code_review_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        code_review_agent.run_code_review_agent(
            "Review the application architecture."
        )
    )

    assert "separation of concerns" in result
    assert "**Knowledge sources:**" in result
    assert "architecture-standards" in result
    assert "architecture-002" in result


def test_code_review_agent_handles_empty_sources(monkeypatch):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "No project-specific findings available.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        code_review_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        code_review_agent.run_code_review_agent(
            "Review this code."
        )
    )

    assert result == "No project-specific findings available."
    assert "Knowledge sources" not in result

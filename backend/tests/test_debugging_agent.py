
import asyncio

from app.agents import debugging_agent


def test_debugging_agent_uses_rag_generation(monkeypatch):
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
            "answer": "The error is caused by an incorrect import.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        debugging_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        debugging_agent.run_debugging_agent(
            "Investigate this Python import error."
        )
    )

    assert isinstance(result, str)

    assert result == (
        "The error is caused by an incorrect import."
    )

    assert captured["prompt"] == (
        "Investigate this Python import error."
    )

    assert captured["n_results"] == 5

    assert "DevForge AI Debugging Agent" in (
        captured["system_instruction"]
    )

    assert "confirmed causes from hypotheses" in (
        captured["system_instruction"]
    )


def test_debugging_agent_includes_knowledge_sources(monkeypatch):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "The project uses FastAPI for its backend.",
            "sources": [
                {
                    "source": "backend-architecture",
                    "document_id": "backend-001",
                    "distance": 0.2,
                }
            ],
            "retrieved_chunks": 1,
            "used_knowledge": True,
        }

    monkeypatch.setattr(
        debugging_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        debugging_agent.run_debugging_agent(
            "Explain the backend architecture."
        )
    )

    assert "FastAPI" in result
    assert "**Knowledge sources:**" in result
    assert "backend-architecture" in result
    assert "backend-001" in result


def test_debugging_agent_handles_empty_sources(monkeypatch):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "Insufficient project information.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        debugging_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        debugging_agent.run_debugging_agent(
            "Investigate an unknown error."
        )
    )

    assert result == "Insufficient project information."
    assert "Knowledge sources" not in result

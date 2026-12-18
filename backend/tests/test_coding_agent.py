
import asyncio

from app.agents import coding_agent


def test_coding_agent_uses_rag_generation(monkeypatch):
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
            "answer": "Here is the generated Python solution.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        coding_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        coding_agent.run_coding_agent(
            "Write a Python factorial function."
        )
    )

    assert isinstance(result, str)

    assert result == (
        "Here is the generated Python solution."
    )

    assert captured["prompt"] == (
        "Write a Python factorial function."
    )

    assert captured["n_results"] == 5

    assert "DevForge AI Coding Agent" in (
        captured["system_instruction"]
    )


def test_coding_agent_includes_knowledge_sources(monkeypatch):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "Use LangGraph to orchestrate the agents.",
            "sources": [
                {
                    "source": "architecture-guide",
                    "document_id": "architecture-001",
                    "distance": 0.25,
                }
            ],
            "retrieved_chunks": 1,
            "used_knowledge": True,
        }

    monkeypatch.setattr(
        coding_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        coding_agent.run_coding_agent(
            "Explain agent orchestration."
        )
    )

    assert "Use LangGraph" in result
    assert "**Knowledge sources:**" in result
    assert "architecture-guide" in result
    assert "architecture-001" in result


def test_coding_agent_handles_empty_sources(monkeypatch):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "Here is your solution.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        coding_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        coding_agent.run_coding_agent(
            "Write a Python function."
        )
    )

    assert result == "Here is your solution."
    assert "Knowledge sources" not in result

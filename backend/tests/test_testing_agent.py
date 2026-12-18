
import asyncio

from app.agents import testing_agent


def test_testing_agent_uses_rag_generation(monkeypatch):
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
            "answer": "Here are the recommended Pytest tests.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        testing_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        testing_agent.run_testing_agent(
            "Generate unit tests for a Python function."
        )
    )

    assert isinstance(result, str)

    assert result == (
        "Here are the recommended Pytest tests."
    )

    assert captured["prompt"] == (
        "Generate unit tests for a Python function."
    )

    assert captured["n_results"] == 5

    assert "DevForge AI Testing Agent" in (
        captured["system_instruction"]
    )


def test_testing_agent_preserves_testing_frameworks(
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
            "answer": "Testing recommendations generated.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        testing_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    asyncio.run(
        testing_agent.run_testing_agent(
            "Recommend a testing framework."
        )
    )

    instructions = captured["system_instruction"]

    assert "Pytest" in instructions
    assert "Jest" in instructions
    assert "Vitest" in instructions
    assert "Cypress" in instructions
    assert "Playwright" in instructions
    assert "Arrange, Act, Assert" in instructions


def test_testing_agent_includes_knowledge_sources(
    monkeypatch,
):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "Use Pytest fixtures for reusable test setup.",
            "sources": [
                {
                    "source": "testing-guidelines",
                    "document_id": "testing-001",
                    "distance": 0.22,
                }
            ],
            "retrieved_chunks": 1,
            "used_knowledge": True,
        }

    monkeypatch.setattr(
        testing_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        testing_agent.run_testing_agent(
            "Explain the project's testing approach."
        )
    )

    assert "Pytest fixtures" in result
    assert "**Knowledge sources:**" in result
    assert "testing-guidelines" in result
    assert "testing-001" in result


def test_testing_agent_handles_empty_sources(monkeypatch):
    async def mock_generate_rag_response(
        prompt,
        n_results,
        system_instruction,
    ):
        return {
            "answer": "No project testing documentation was found.",
            "sources": [],
            "retrieved_chunks": 0,
            "used_knowledge": False,
        }

    monkeypatch.setattr(
        testing_agent,
        "generate_rag_response",
        mock_generate_rag_response,
    )

    result = asyncio.run(
        testing_agent.run_testing_agent(
            "Explain the project's testing approach."
        )
    )

    assert result == (
        "No project testing documentation was found."
    )

    assert "Knowledge sources" not in result


import asyncio

from app.services import rag_generation_service


def test_build_context_includes_document_content():
    chunks = [
        {
            "id": "document-001_0",
            "content": "Docker executes isolated Python tests.",
            "metadata": {
                "source": "docker-guide",
                "document_id": "document-001",
            },
            "distance": 0.25,
        }
    ]

    context = rag_generation_service.build_context(chunks)

    assert "Docker executes isolated Python tests." in context
    assert "docker-guide" in context
    assert "document-001" in context


def test_build_context_handles_empty_results():
    context = rag_generation_service.build_context([])

    assert "No relevant documents were found" in context


def test_build_context_respects_character_limit():
    chunks = [
        {
            "id": "large-document_0",
            "content": "A" * 20000,
            "metadata": {
                "source": "large-document",
                "document_id": "large-document",
            },
            "distance": 0.2,
        }
    ]

    context = rag_generation_service.build_context(chunks)

    assert len(context) <= rag_generation_service.MAX_CONTEXT_CHARACTERS


def test_generate_rag_response_uses_retrieved_knowledge(monkeypatch):
    retrieved_chunks = [
        {
            "id": "document-001_0",
            "content": "LangGraph orchestrates DevForge AI agents.",
            "metadata": {
                "source": "architecture-guide",
                "document_id": "document-001",
            },
            "distance": 0.3,
        }
    ]

    captured = {}

    def mock_search(query, n_results):
        captured["query"] = query
        captured["n_results"] = n_results
        return retrieved_chunks

    async def mock_generate_ai_response(
        prompt,
        system_instruction=None,
    ):
        captured["prompt"] = prompt
        captured["system_instruction"] = system_instruction
        return "LangGraph orchestrates the DevForge AI agents."

    monkeypatch.setattr(
        rag_generation_service.rag_service,
        "search",
        mock_search,
    )

    monkeypatch.setattr(
        rag_generation_service,
        "generate_ai_response",
        mock_generate_ai_response,
    )

    result = asyncio.run(
        rag_generation_service.generate_rag_response(
            prompt="Which technology orchestrates the agents?",
            n_results=5,
        )
    )

    assert result["used_knowledge"] is True
    assert result["retrieved_chunks"] == 1

    assert "LangGraph orchestrates the DevForge AI agents." == (
        result["answer"]
    )

    assert result["sources"][0]["source"] == "architecture-guide"

    assert (
        captured["query"]
        == "Which technology orchestrates the agents?"
    )

    assert "LangGraph orchestrates DevForge AI agents." in (
        captured["prompt"]
    )

    assert "reference material only" in captured["prompt"]
    assert captured["system_instruction"] is not None


def test_generate_rag_response_handles_no_knowledge(monkeypatch):
    captured = {}

    def mock_search(query, n_results):
        return []

    async def mock_generate_ai_response(
        prompt,
        system_instruction=None,
    ):
        captured["prompt"] = prompt
        return "I could not find relevant project documentation."

    monkeypatch.setattr(
        rag_generation_service.rag_service,
        "search",
        mock_search,
    )

    monkeypatch.setattr(
        rag_generation_service,
        "generate_ai_response",
        mock_generate_ai_response,
    )

    result = asyncio.run(
        rag_generation_service.generate_rag_response(
            prompt="Explain an unknown project feature."
        )
    )

    assert result["used_knowledge"] is False
    assert result["retrieved_chunks"] == 0
    assert result["sources"] == []
    assert "No relevant documents were found" in captured["prompt"]


def test_generate_rag_response_rejects_empty_prompt():
    try:
        asyncio.run(
            rag_generation_service.generate_rag_response(
                prompt=" "
            )
        )
        assert False, "Expected ValueError."
    except ValueError as error:
        assert "prompt cannot be empty" in str(error)


def test_generate_rag_response_rejects_invalid_retrieval_limit():
    try:
        asyncio.run(
            rag_generation_service.generate_rag_response(
                prompt="Test query",
                n_results=11,
            )
        )
        assert False, "Expected ValueError."
    except ValueError as error:
        assert "between 1 and 10" in str(error)


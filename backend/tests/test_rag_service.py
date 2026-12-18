
import chromadb
import pytest

from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
)

from app.services.rag_service import (
    RAGService,
    split_text,
)


@pytest.fixture
def rag(tmp_path):
    """Create an isolated temporary ChromaDB instance."""

    client = chromadb.PersistentClient(
        path=str(tmp_path),
    )

    service = RAGService.__new__(RAGService)
    service.client = client
    service.embedding_function = DefaultEmbeddingFunction()

    service.collection = client.get_or_create_collection(
        name="rag_test_collection",
        embedding_function=service.embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    yield service

    client.delete_collection("rag_test_collection")


def test_split_text_returns_chunks():
    text = "DevForge AI knowledge. " * 100

    chunks = split_text(
        text,
        chunk_size=300,
        chunk_overlap=50,
    )

    assert len(chunks) > 1
    assert all(chunks)


def test_split_text_handles_empty_input():
    assert split_text("") == []
    assert split_text("   ") == []


def test_split_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_text(
            "Some text",
            chunk_size=100,
            chunk_overlap=100,
        )


def test_index_text_creates_document(rag):
    result = rag.index_text(
        text="FastAPI powers the DevForge AI backend.",
        source="test-document",
        document_id="document-001",
    )

    assert result["status"] == "indexed"
    assert result["chunks_created"] == 1
    assert rag.collection.count() == 1


def test_search_retrieves_relevant_content(rag):
    rag.index_text(
        text=(
            "LangGraph orchestrates the coding, "
            "debugging and testing agents."
        ),
        source="architecture",
        document_id="document-002",
    )

    results = rag.search(
        "Which technology orchestrates the agents?",
        n_results=1,
    )

    assert len(results) == 1
    assert "LangGraph" in results[0]["content"]
    assert results[0]["metadata"]["document_id"] == "document-002"


def test_index_text_preserves_metadata(rag):
    rag.index_text(
        text="Docker runs isolated Python tests.",
        source="docker-guide",
        document_id="document-003",
        metadata={"category": "testing"},
    )

    results = rag.search("Python tests", n_results=1)

    assert results[0]["metadata"]["category"] == "testing"
    assert results[0]["metadata"]["source"] == "docker-guide"


def test_delete_document_removes_chunks(rag):
    rag.index_text(
        text="DevForge AI uses Gemini.",
        source="test-document",
        document_id="document-004",
    )

    result = rag.delete_document("document-004")

    assert result["status"] == "deleted"
    assert result["chunks_deleted"] == 1
    assert rag.collection.count() == 0


def test_search_empty_collection(rag):
    results = rag.search("Anything")

    assert results == []


def test_index_text_rejects_empty_content(rag):
    with pytest.raises(ValueError):
        rag.index_text(
            text="",
            source="empty-document",
        )


def test_index_text_rejects_empty_source(rag):
    with pytest.raises(ValueError):
        rag.index_text(
            text="Some useful content.",
            source="",
        )

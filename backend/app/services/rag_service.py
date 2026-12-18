
import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
)


# Persistent storage inside backend/data/chroma.
BACKEND_DIR = Path(__file__).resolve().parents[2]
CHROMA_DIRECTORY = BACKEND_DIR / "data" / "chroma"

COLLECTION_NAME = "devforge_knowledge"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks.

    Overlap helps preserve context between neighbouring chunks.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative "
            "and smaller than the chunk size."
        )

    cleaned_text = text.strip()
    chunks = []

    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Prefer splitting at a word boundary.
        if end < text_length:
            boundary = cleaned_text.rfind(
                " ",
                start + int(chunk_size * 0.6),
                end,
            )

            if boundary > start:
                end = boundary

        chunk = cleaned_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = end - chunk_overlap

        # Guarantee forward progress.
        start = max(next_start, start + 1)

    return chunks


class RAGService:
    """
    Persistent Retrieval-Augmented Generation service.

    Uses ChromaDB for vector storage and its default
    ONNX embedding function for local embeddings.
    """

    def __init__(self) -> None:
        CHROMA_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIRECTORY),
        )

        self.embedding_function = DefaultEmbeddingFunction()

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_function,
            metadata={
                "description": (
                    "DevForge AI software engineering knowledge base"
                ),
                "hnsw:space": "cosine",
            },
        )

    def index_text(
        self,
        text: str,
        source: str,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> dict[str, Any]:
        """
        Split and index a text document in ChromaDB.
        """

        if not text or not text.strip():
            raise ValueError("Document text cannot be empty.")

        if not source or not source.strip():
            raise ValueError("Document source cannot be empty.")

        chunks = split_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            raise ValueError("No indexable text chunks were produced.")

        document_id = document_id or str(uuid.uuid4())

        base_metadata = dict(metadata or {})

        # ChromaDB metadata supports scalar values.
        for key, value in base_metadata.items():
            if not isinstance(key, str):
                raise ValueError("Metadata keys must be strings.")

            if value is not None and not isinstance(
                value,
                (str, int, float, bool),
            ):
                raise ValueError(
                    f"Unsupported metadata value for '{key}'."
                )

        # Keep reserved metadata fields under service control.
        base_metadata = {
            key: value
            for key, value in base_metadata.items()
            if key not in {
                "document_id",
                "source",
                "chunk_index",
            }
            and value is not None
        }

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):
            ids.append(f"{document_id}_{index}")

            documents.append(chunk)

            metadatas.append({
                **base_metadata,
                "document_id": document_id,
                "source": source,
                "chunk_index": index,
            })

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        return {
            "document_id": document_id,
            "source": source,
            "chunks_created": len(chunks),
            "status": "indexed",
        }

    def search(
        self,
        query: str,
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most semantically relevant chunks.
        """

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if n_results < 1:
            raise ValueError("n_results must be at least 1.")

        collection_count = self.collection.count()

        if collection_count == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, collection_count),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]
        ids = results.get("ids") or [[]]

        retrieved_chunks = []

        for index, document in enumerate(documents[0]):
            retrieved_chunks.append({
                "id": ids[0][index],
                "content": document,
                "metadata": metadatas[0][index] or {},
                "distance": distances[0][index],
            })

        return retrieved_chunks

    def delete_document(
        self,
        document_id: str,
    ) -> dict[str, Any]:
        """
        Delete every indexed chunk belonging to a document.
        """

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        existing = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )

        ids = existing.get("ids", [])

        if ids:
            self.collection.delete(ids=ids)

        return {
            "document_id": document_id,
            "chunks_deleted": len(ids),
            "status": "deleted",
        }

    def get_stats(self) -> dict[str, Any]:
        """
        Return basic knowledge-base statistics.
        """

        return {
            "collection": COLLECTION_NAME,
            "total_chunks": self.collection.count(),
            "storage_directory": str(CHROMA_DIRECTORY),
        }


# Shared service instance for the backend.
rag_service = RAGService()

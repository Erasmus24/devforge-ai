
import logging

from fastapi import APIRouter, HTTPException

from app.models.rag import (
    KnowledgeIndexRequest,
    KnowledgeIndexResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeSearchResult,
    KnowledgeDeleteResponse,
    KnowledgeStatsResponse,
)

from app.services.rag_service import rag_service


router = APIRouter(
    prefix="/api/ai/knowledge",
    tags=["Knowledge Base"],
)

logger = logging.getLogger(__name__)


@router.post(
    "/index",
    response_model=KnowledgeIndexResponse,
)
async def index_knowledge(
    request: KnowledgeIndexRequest,
):
    """Index a text document into the knowledge base."""

    try:
        result = rag_service.index_text(
            text=request.text,
            source=request.source,
            metadata=request.metadata,
            document_id=request.document_id,
        )

        return KnowledgeIndexResponse(**result)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Knowledge indexing failed")

        raise HTTPException(
            status_code=500,
            detail="Knowledge indexing could not be completed.",
        ) from error


@router.post(
    "/search",
    response_model=KnowledgeSearchResponse,
)
async def search_knowledge(
    request: KnowledgeSearchRequest,
):
    """Retrieve semantically relevant knowledge chunks."""

    try:
        results = rag_service.search(
            query=request.query,
            n_results=request.n_results,
        )

        formatted_results = [
            KnowledgeSearchResult(**result)
            for result in results
        ]

        return KnowledgeSearchResponse(
            query=request.query,
            results=formatted_results,
            total_results=len(formatted_results),
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Knowledge search failed")

        raise HTTPException(
            status_code=500,
            detail="Knowledge search could not be completed.",
        ) from error


@router.delete(
    "/{document_id}",
    response_model=KnowledgeDeleteResponse,
)
async def delete_knowledge(
    document_id: str,
):
    """Delete an indexed document and all its chunks."""

    try:
        result = rag_service.delete_document(document_id)

        return KnowledgeDeleteResponse(**result)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Knowledge deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Knowledge deletion could not be completed.",
        ) from error


@router.get(
    "/stats",
    response_model=KnowledgeStatsResponse,
)
async def knowledge_stats():
    """Return knowledge-base statistics."""

    try:
        return KnowledgeStatsResponse(
            **rag_service.get_stats()
        )

    except Exception as error:
        logger.exception("Knowledge statistics retrieval failed")

        raise HTTPException(
            status_code=500,
            detail="Knowledge statistics are currently unavailable.",
        ) from error

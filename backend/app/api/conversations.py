import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.services import conversation_store


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/conversations",
    tags=["Playground Conversations"],
)


class ConversationMessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    model_id: str | None = None
    provider: str | None = None
    strategy: str | None = None
    system_instruction: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    created_at: str


class ConversationSummaryResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ConversationMessageResponse]


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummaryResponse]
    total: int
    limit: int
    offset: int


class ConversationDeleteResponse(BaseModel):
    conversation_id: str
    status: str


@router.get("", response_model=ConversationListResponse)
async def list_playground_conversations(
    search: str = Query(default="", max_length=200),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Search and paginate saved Playground conversations."""

    try:
        return conversation_store.list_conversations(
            search=search,
            limit=limit,
            offset=offset,
        )

    except Exception:
        logger.exception("Failed to list Playground conversations.")
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversations.",
        )


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
)
async def get_playground_conversation(conversation_id: str):
    """Retrieve one saved conversation and its messages."""

    try:
        conversation = conversation_store.get_conversation(
            conversation_id
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return conversation

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Failed to retrieve Playground conversation %s.",
            conversation_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve the conversation.",
        )


@router.delete(
    "/{conversation_id}",
    response_model=ConversationDeleteResponse,
)
async def delete_playground_conversation(conversation_id: str):
    """Delete a saved conversation and its messages."""

    try:
        deleted = conversation_store.delete_conversation(
            conversation_id
        )

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        return ConversationDeleteResponse(
            conversation_id=conversation_id,
            status="deleted",
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Failed to delete Playground conversation %s.",
            conversation_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to delete the conversation.",
        )
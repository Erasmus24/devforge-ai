
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.llm_service import generate_ai_response

router = APIRouter(prefix="/api/ai", tags=["AI"])

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)


class ChatResponse(BaseModel):
    answer: str


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:
        answer = await generate_ai_response(request.prompt)

        return ChatResponse(answer=answer)

    except ValueError as error:
        logger.error("Configuration error: %s", error)

        raise HTTPException(
            status_code=503,
            detail="AI service configuration is incomplete."
        )

    except Exception:
        logger.exception("AI generation failed")

        raise HTTPException(
            status_code=503,
            detail="AI providers are currently unavailable. Please try again shortly."
        )

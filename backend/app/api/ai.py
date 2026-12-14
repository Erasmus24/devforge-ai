
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.llm_service import generate_ai_response
from app.agents.coding_agent import run_coding_agent
from app.agents.debugging_agent import run_debugging_agent
from app.agents.testing_agent import run_testing_agent
from app.agents.code_review_agent import run_code_review_agent
from app.agents.graph_service import run_coding_workflow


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
    except ValueError:
        logger.exception("General AI configuration error")
        raise HTTPException(
            status_code=503,
            detail="AI service configuration is incomplete."
        )
    except Exception:
        logger.exception("General AI generation failed")
        raise HTTPException(
            status_code=503,
            detail="AI providers are currently unavailable. Please try again shortly."
        )


@router.post("/coding", response_model=ChatResponse)
async def coding(request: ChatRequest):
    try:
        answer = await run_coding_agent(request.prompt)
        return ChatResponse(answer=answer)
    except ValueError:
        logger.exception("Coding agent configuration error")
        raise HTTPException(
            status_code=503,
            detail="AI service configuration is incomplete."
        )
    except Exception:
        logger.exception("Coding agent execution failed")
        raise HTTPException(
            status_code=503,
            detail="Coding Agent is currently unavailable. Please try again shortly."
        )


@router.post("/debugging", response_model=ChatResponse)
async def debugging(request: ChatRequest):
    try:
        answer = await run_debugging_agent(request.prompt)
        return ChatResponse(answer=answer)
    except ValueError:
        logger.exception("Debugging agent configuration error")
        raise HTTPException(
            status_code=503,
            detail="AI service configuration is incomplete."
        )
    except Exception:
        logger.exception("Debugging agent execution failed")
        raise HTTPException(
            status_code=503,
            detail="Debugging Agent is currently unavailable. Please try again shortly."
        )


@router.post("/testing", response_model=ChatResponse)
async def testing(request: ChatRequest):
    try:
        answer = await run_testing_agent(request.prompt)
        return ChatResponse(answer=answer)
    except ValueError:
        logger.exception("Testing agent configuration error")
        raise HTTPException(
            status_code=503,
            detail="AI service configuration is incomplete."
        )
    except Exception:
        logger.exception("Testing agent execution failed")
        raise HTTPException(
            status_code=503,
            detail="Testing Agent is currently unavailable. Please try again shortly."
        )


@router.post("/code-review", response_model=ChatResponse)
async def code_review(request: ChatRequest):
    try:
        answer = await run_code_review_agent(request.prompt)
        return ChatResponse(answer=answer)
    except ValueError:
        logger.exception("Code Review Agent configuration error")
        raise HTTPException(
            status_code=503,
            detail="AI service configuration is incomplete."
        )
    except Exception:
        logger.exception("Code Review Agent execution failed")
        raise HTTPException(
            status_code=503,
            detail="Code Review Agent is currently unavailable. Please try again shortly."
        )

@router.post("/workflow/coding", response_model=ChatResponse)
async def coding_workflow(request: ChatRequest):
    """
    Execute the Coding Agent through LangGraph.
    """

    try:
        answer = await run_coding_workflow(request.prompt)

        return ChatResponse(answer=answer)

    except Exception as error:
        logger.exception("LangGraph coding workflow failed")

        raise HTTPException(
            status_code=503,
            detail="The LangGraph coding workflow is currently unavailable."
        ) from error
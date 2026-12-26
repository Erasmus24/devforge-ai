
import os
import logging
import asyncio
import contextvars
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

# Load environment variables from backend/.env
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger(__name__)

PRIMARY_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL",
    "gemini-3.5-flash-lite"
)

SECONDARY_FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL_2",
    "gemini-3.1-flash-lite"
)

# Maximum time allowed for one model attempt.
MODEL_TIMEOUT_SECONDS = 20

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are DevForge AI, an expert software engineering assistant. "
    "Help developers write, understand, debug, test and improve code. "
    "Provide accurate, practical and maintainable solutions. "
    "Explain technical concepts clearly and provide code examples "
    "when useful."
)

TRANSIENT_ERRORS = {408, 429, 500, 502, 503, 504}

_PLAYGROUND_ATTEMPTS = contextvars.ContextVar(
    "playground_attempts",
    default=None,
)


def _safe_error_category(error: Exception) -> str:
    if isinstance(error, asyncio.TimeoutError):
        return "timeout"
    if isinstance(error, errors.APIError):
        return "provider_error"
    if isinstance(error, RuntimeError):
        return "empty_response"
    return "unexpected_error"


def _record_playground_attempt(
    model: str,
    status: str,
    started_at: float,
    usage=None,
    error: Exception | None = None,
) -> None:
    attempts = _PLAYGROUND_ATTEMPTS.get()

    if attempts is None:
        return

    def token_value(field):
        value = getattr(usage, field, None) if usage is not None else None
        return value if isinstance(value, int) and value >= 0 else None

    attempts.append({
        "model_id": model,
        "attempt_number": len(attempts) + 1,
        "status": status,
        "input_tokens": token_value("prompt_token_count"),
        "output_tokens": token_value("candidates_token_count"),
        "total_tokens": token_value("total_token_count"),
        "duration_ms": max(0, round((time.perf_counter() - started_at) * 1000)),
        "error_category": _safe_error_category(error) if error else None,
    })


async def _run_playground_attempt(
    client,
    model: str,
    prompt: str,
    system_instruction: str,
    temperature: float,
    max_output_tokens: int,
) -> str:
    attempts = _PLAYGROUND_ATTEMPTS.get()
    previous_count = len(attempts) if attempts is not None else 0
    started_at = time.perf_counter()

    try:
        answer = await generate_with_model(
            client,
            model,
            prompt,
            system_instruction,
            temperature,
            max_output_tokens,
        )

        if attempts is not None and len(attempts) == previous_count:
            _record_playground_attempt(
                model, "success", started_at
            )

        return answer

    except Exception as error:
        if attempts is not None and len(attempts) == previous_count:
            status = (
                "timeout"
                if isinstance(error, asyncio.TimeoutError)
                else "failed"
            )
            _record_playground_attempt(
                model, status, started_at, error=error
            )
        raise


async def generate_with_model(
    client,
    model: str,
    prompt: str,
    system_instruction: str,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
) -> str:

    started_at = time.perf_counter()

    try:
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            ),
            timeout=MODEL_TIMEOUT_SECONDS,
        )

        if not response.text:
            raise RuntimeError(
                "The AI model returned an empty response."
            )

        _record_playground_attempt(
            model,
            "success",
            started_at,
            usage=getattr(response, "usage_metadata", None),
        )

        return response.text

    except Exception as error:
        status = (
            "timeout"
            if isinstance(error, asyncio.TimeoutError)
            else "failed"
        )

        _record_playground_attempt(
            model,
            status,
            started_at,
            error=error,
        )
        raise


async def generate_ai_response(
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
) -> str:

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "Gemini API key is not configured."
        )

    client = genai.Client(api_key=api_key)

    instruction = (
        system_instruction or DEFAULT_SYSTEM_INSTRUCTION
    )

    models = [
        PRIMARY_MODEL,
        FALLBACK_MODEL,
        SECONDARY_FALLBACK_MODEL,
    ]

    last_error = None

    for index, model in enumerate(models):

        try:
            logger.info(
                "Attempting Gemini model: %s",
                model
            )

            answer = await generate_with_model(
                client,
                model,
                prompt,
                instruction,
                temperature,
                max_output_tokens,
            )

            logger.info(
                "Model %s generated a response successfully.",
                model
            )

            return answer

        except asyncio.TimeoutError as error:

            last_error = error

            logger.warning(
                "Model %s exceeded the %s-second timeout.",
                model,
                MODEL_TIMEOUT_SECONDS,
            )

            if index < len(models) - 1:
                logger.info(
                    "Moving to fallback model: %s",
                    models[index + 1]
                )

        except errors.APIError as error:

            last_error = error

            if error.code not in TRANSIENT_ERRORS:
                logger.exception(
                    "Model %s failed with a non-transient error.",
                    model
                )
                raise

            if index < len(models) - 1:
                logger.warning(
                    "Model %s returned HTTP %s. "
                    "Trying next model: %s",
                    model,
                    error.code,
                    models[index + 1]
                )
            else:
                logger.error(
                    "All configured Gemini models failed."
                )

        except Exception:
            logger.exception(
                "Unexpected error while using model %s.",
                model
            )
            raise

    raise RuntimeError(
        "All configured Gemini models failed or timed out. "
        f"Last error: {last_error}"
    ) from last_error


async def _generate_playground_response(
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    model_id: str | None = None,
) -> dict:

    models = [
        PRIMARY_MODEL,
        FALLBACK_MODEL,
        SECONDARY_FALLBACK_MODEL,
    ]

    if model_id is not None and model_id not in models:
        raise ValueError("The selected model is not available.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is not configured.")

    client = genai.Client(api_key=api_key)

    instruction = system_instruction or DEFAULT_SYSTEM_INSTRUCTION

    # Explicit selection: use only the requested model.
    if model_id is not None:
        logger.info("Playground using explicitly selected model: %s", model_id)

        answer = await _run_playground_attempt(
            client,
            model_id,
            prompt,
            instruction,
            temperature,
            max_output_tokens,
        )

        return {
            "answer": answer,
            "model_id": model_id,
            "provider": "Gemini",
            "strategy": "selected",
        }

    # Automatic mode: retain the existing fallback order.
    last_error = None

    for index, model in enumerate(models):
        try:
            logger.info("Playground attempting Gemini model: %s", model)

            answer = await _run_playground_attempt(
                client,
                model,
                prompt,
                instruction,
                temperature,
                max_output_tokens,
            )

            return {
                "answer": answer,
                "model_id": model,
                "provider": "Gemini",
                "strategy": "automatic_fallback",
            }

        except asyncio.TimeoutError as error:
            last_error = error

            logger.warning(
                "Playground model %s exceeded the %s-second timeout.",
                model,
                MODEL_TIMEOUT_SECONDS,
            )

            if index < len(models) - 1:
                logger.info(
                    "Playground moving to fallback model: %s",
                    models[index + 1],
                )

        except errors.APIError as error:
            last_error = error

            if error.code not in TRANSIENT_ERRORS:
                logger.exception(
                    "Playground model %s failed with a non-transient error.",
                    model,
                )
                raise

            if index < len(models) - 1:
                logger.warning(
                    "Playground model %s returned HTTP %s. "
                    "Trying %s.",
                    model,
                    error.code,
                    models[index + 1],
                )

    raise RuntimeError(
        "All configured Gemini models failed or timed out. "
        f"Last error: {last_error}"
    ) from last_error

async def generate_playground_response(
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    model_id: str | None = None,
) -> dict:
    generation_id = str(uuid.uuid4())
    attempts = []
    token = _PLAYGROUND_ATTEMPTS.set(attempts)

    try:
        result = await _generate_playground_response(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            model_id=model_id,
        )

        result["generation_id"] = generation_id
        result["attempts"] = list(attempts)
        return result

    except Exception as error:
        error.playground_generation_id = generation_id
        error.playground_attempts = list(attempts)
        raise

    finally:
        _PLAYGROUND_ATTEMPTS.reset(token)
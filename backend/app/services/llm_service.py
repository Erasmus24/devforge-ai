
import os
import logging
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

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are DevForge AI, an expert software engineering assistant. "
    "Help developers write, understand, debug, test and improve code. "
    "Provide accurate, practical and maintainable solutions. "
    "Explain technical concepts clearly and provide code examples "
    "when useful."
)

TRANSIENT_ERRORS = {408, 429, 500, 502, 503, 504}

async def generate_with_model(
    client,
    model: str,
    prompt: str,
    system_instruction: str
) -> str:

    response = await client.aio.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            max_output_tokens=2048,
        ),
    )

    if not response.text:
        raise RuntimeError("The AI model returned an empty response.")

    return response.text

async def generate_ai_response(
    prompt: str,
    system_instruction: str | None = None
) -> str:

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is not configured.")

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
                instruction
            )

            logger.info(
                "Model %s generated a response successfully.",
                model
            )

            return answer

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

    if last_error:
        raise last_error

    raise RuntimeError("No Gemini models were available.")
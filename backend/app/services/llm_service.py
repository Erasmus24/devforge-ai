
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

# Errors where switching providers/models may help.
TRANSIENT_ERRORS = {429, 500, 502, 503, 504}


async def generate_with_model(client, model: str, prompt: str) -> str:

    response = await client.aio.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are DevForge AI, an expert software engineering assistant. "
                "Help developers write, understand, debug, test and improve code. "
                "Provide accurate, practical and maintainable solutions. "
                "Explain technical concepts clearly and provide code examples "
                "when useful."
            ),
            temperature=0.2,
            max_output_tokens=2048,
        ),
    )

    if not response.text:
        raise RuntimeError("The AI model returned an empty response.")

    return response.text


async def generate_ai_response(prompt: str) -> str:

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is not configured.")

    client = genai.Client(api_key=api_key)

    try:
        logger.info("Generating response using primary model: %s", PRIMARY_MODEL)

        answer = await generate_with_model(
            client,
            PRIMARY_MODEL,
            prompt
        )

        logger.info("Primary model generated a response successfully.")

        return answer

    except errors.APIError as error:

        if error.code not in TRANSIENT_ERRORS:
            logger.exception("Primary Gemini model failed with a non-transient error.")
            raise

        logger.warning(
            "Primary model %s returned HTTP %s. Trying fallback model %s.",
            PRIMARY_MODEL,
            error.code,
            FALLBACK_MODEL
        )

    # Attempt fallback after a transient primary-model failure.
    try:
        answer = await generate_with_model(
            client,
            FALLBACK_MODEL,
            prompt
        )

        logger.info("Fallback model generated a response successfully.")

        return answer

    except Exception:
        logger.exception("Both primary and fallback generation attempts failed.")
        raise

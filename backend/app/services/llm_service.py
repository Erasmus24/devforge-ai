
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

async def generate_ai_response(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is not configured.")

    client = genai.Client(api_key=api_key)

    response = await client.aio.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are DevForge AI, an expert software "
                "engineering assistant. Help developers "
                "write, understand, debug, test and improve code. "
                "Explain your reasoning clearly and provide "
                "practical, maintainable solutions."
            ),
            temperature=0.2,
            max_output_tokens=2048,
        ),
    )

    if not response.text:
        raise RuntimeError("The AI model returned an empty response.")

    return response.text
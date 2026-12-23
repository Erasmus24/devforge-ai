import os

from app.services.llm_service import (
    PRIMARY_MODEL,
    FALLBACK_MODEL,
    SECONDARY_FALLBACK_MODEL,
)


def _build_model_entry(
    model_id: str,
    role: str,
    environment_variable: str,
) -> dict:
    return {
        "id": model_id,
        "name": model_id,
        "provider": "Google Gemini",
        "role": role,
        "configuration_source": (
            "environment"
            if os.getenv(environment_variable)
            else "default"
        ),
        "configured": bool(model_id),
        "selectable": bool(model_id),
        "capabilities": ["text_generation"],
        "context_window": None,
        "supports_vision": None,
        "supports_tools": None,
    }


def get_model_catalogue() -> dict:
    models = [
        _build_model_entry(
            PRIMARY_MODEL,
            "primary",
            "GEMINI_MODEL",
        ),
        _build_model_entry(
            FALLBACK_MODEL,
            "fallback",
            "GEMINI_FALLBACK_MODEL",
        ),
        _build_model_entry(
            SECONDARY_FALLBACK_MODEL,
            "secondary_fallback",
            "GEMINI_FALLBACK_MODEL_2",
        ),
    ]

    return {
        "provider": "Google Gemini",
        "models": models,
        "total": len(models),
        "selection_enabled": any(
            model["selectable"] for model in models
        ),
    }


def get_selectable_model_ids() -> set[str]:
    catalogue = get_model_catalogue()

    return {
        model["id"]
        for model in catalogue["models"]
        if model["selectable"]
    }
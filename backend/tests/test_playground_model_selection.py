import asyncio

import pytest

from app.services import llm_service


def prepare_service(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")

    monkeypatch.setattr(
        llm_service.genai,
        "Client",
        lambda api_key: object(),
    )


def test_explicit_model_selection_uses_only_selected_model(monkeypatch):
    prepare_service(monkeypatch)

    calls = []

    async def mock_generate_with_model(
        client,
        model,
        prompt,
        instruction,
        temperature,
        max_output_tokens,
    ):
        calls.append(model)
        return "Response from selected model."

    monkeypatch.setattr(
        llm_service,
        "generate_with_model",
        mock_generate_with_model,
    )

    result = asyncio.run(
        llm_service.generate_playground_response(
            prompt="Explain AI agents.",
            model_id=llm_service.FALLBACK_MODEL,
        )
    )

    assert result["answer"] == "Response from selected model."
    assert result["model_id"] == llm_service.FALLBACK_MODEL
    assert result["provider"] == "Gemini"
    assert result["strategy"] == "selected"
    assert result["generation_id"]
    assert len(result["attempts"]) == 1
    assert result["attempts"][0]["model_id"] == llm_service.FALLBACK_MODEL
    assert result["attempts"][0]["attempt_number"] == 1
    assert result["attempts"][0]["status"] == "success"
    assert result["attempts"][0]["input_tokens"] is None
    assert result["attempts"][0]["output_tokens"] is None
    assert result["attempts"][0]["total_tokens"] is None
    assert result["attempts"][0]["duration_ms"] >= 0

    assert calls == [llm_service.FALLBACK_MODEL]


def test_explicit_model_failure_does_not_trigger_fallback(monkeypatch):
    prepare_service(monkeypatch)

    calls = []

    async def mock_generate_with_model(
        client,
        model,
        prompt,
        instruction,
        temperature,
        max_output_tokens,
    ):
        calls.append(model)
        raise RuntimeError("Selected model failed.")

    monkeypatch.setattr(
        llm_service,
        "generate_with_model",
        mock_generate_with_model,
    )

    with pytest.raises(
        RuntimeError,
        match="Selected model failed",
    ) as exc_info:
        asyncio.run(
            llm_service.generate_playground_response(
                prompt="Explain AI agents.",
                model_id=llm_service.FALLBACK_MODEL,
            )
        )

    assert exc_info.value.playground_generation_id
    attempts = exc_info.value.playground_attempts
    assert len(attempts) == 1
    assert attempts[0]["model_id"] == llm_service.FALLBACK_MODEL
    assert attempts[0]["attempt_number"] == 1
    assert attempts[0]["status"] == "failed"

    assert calls == [llm_service.FALLBACK_MODEL]


def test_automatic_mode_falls_back_after_timeout(monkeypatch):
    prepare_service(monkeypatch)

    calls = []

    async def mock_generate_with_model(
        client,
        model,
        prompt,
        instruction,
        temperature,
        max_output_tokens,
    ):
        calls.append(model)

        if model == llm_service.PRIMARY_MODEL:
            raise asyncio.TimeoutError()

        return "Response from fallback model."

    monkeypatch.setattr(
        llm_service,
        "generate_with_model",
        mock_generate_with_model,
    )

    result = asyncio.run(
        llm_service.generate_playground_response(
            prompt="Explain AI agents.",
        )
    )

    assert result["answer"] == "Response from fallback model."
    assert result["model_id"] == llm_service.FALLBACK_MODEL
    assert result["provider"] == "Gemini"
    assert result["strategy"] == "automatic_fallback"

    assert calls == [
        llm_service.PRIMARY_MODEL,
        llm_service.FALLBACK_MODEL,
    ]

    attempts = result["attempts"]
    assert len(attempts) == 2

    assert attempts[0]["model_id"] == llm_service.PRIMARY_MODEL
    assert attempts[0]["attempt_number"] == 1
    assert attempts[0]["status"] == "timeout"

    assert attempts[1]["model_id"] == llm_service.FALLBACK_MODEL
    assert attempts[1]["attempt_number"] == 2
    assert attempts[1]["status"] == "success"

    assert result["generation_id"]
    assert all(attempt["duration_ms"] >= 0 for attempt in attempts)
import json
from unittest.mock import AsyncMock

import pytest

from app.services import customer_support_service as service


VALID_CLASSIFICATION = {
    "category": "billing",
    "priority": "high",
    "confidence": 0.94,
    "reasoning": "The customer reports an incorrect invoice charge.",
}


def test_parse_json_response_returns_object():
    response = json.dumps(VALID_CLASSIFICATION)

    assert service._parse_json_response(response) == VALID_CLASSIFICATION


def test_parse_json_response_accepts_markdown_json_fence():
    response = (
        "```json\n"
        + json.dumps(VALID_CLASSIFICATION)
        + "\n```"
    )

    assert service._parse_json_response(response) == VALID_CLASSIFICATION


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "not valid json",
        "[]",
        "null",
        '"text"',
    ],
)
def test_parse_json_response_rejects_invalid_responses(response):
    with pytest.raises(service.TicketClassificationError):
        service._parse_json_response(response)


def test_validate_classification_normalizes_confidence_and_reasoning():
    result = {
        **VALID_CLASSIFICATION,
        "confidence": 1,
        "reasoning": "  Incorrect invoice charge.  ",
    }

    validated = service._validate_classification(result)

    assert validated["confidence"] == 1.0
    assert validated["reasoning"] == "Incorrect invoice charge."


@pytest.mark.parametrize(
    "changes",
    [
        {"category": "unknown"},
        {"priority": "critical"},
        {"confidence": -0.1},
        {"confidence": 1.1},
        {"confidence": True},
        {"confidence": "0.9"},
        {"confidence": 10**10000},
        {"reasoning": ""},
        {"reasoning": "x" * 501},
        {"extra_field": "not allowed"},
    ],
)
def test_validate_classification_rejects_invalid_values(changes):
    result = {**VALID_CLASSIFICATION, **changes}

    with pytest.raises(service.TicketClassificationError):
        service._validate_classification(result)


def test_validate_classification_rejects_missing_fields():
    result = dict(VALID_CLASSIFICATION)
    del result["reasoning"]

    with pytest.raises(service.TicketClassificationError):
        service._validate_classification(result)


@pytest.mark.asyncio
async def test_classify_ticket_returns_validated_classification(monkeypatch):
    generate = AsyncMock(return_value=json.dumps(VALID_CLASSIFICATION))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    result = await service.classify_ticket(
        text="I was charged twice for my subscription.",
    )

    assert result == {
        **VALID_CLASSIFICATION,
        "confidence": 0.94,
    }

    generate.assert_awaited_once()
    kwargs = generate.await_args.kwargs

    assert "I was charged twice" in kwargs["prompt"]
    assert "untrusted data" in kwargs["system_instruction"]
    assert kwargs["temperature"] == 0.1
    assert kwargs["max_output_tokens"] == 512


@pytest.mark.asyncio
async def test_classify_ticket_includes_structured_input(monkeypatch):
    generate = AsyncMock(return_value=json.dumps(VALID_CLASSIFICATION))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    ticket_data = {
        "ticket_id": "T-100",
        "customer_tier": "premium",
        "amount": 125.50,
    }

    await service.classify_ticket(
        text="Please investigate this charge.",
        data=ticket_data,
    )

    payload = json.loads(generate.await_args.kwargs["prompt"])

    assert payload["ticket_text"] == "Please investigate this charge."
    assert payload["structured_ticket_data"] == ticket_data


@pytest.mark.asyncio
async def test_classify_ticket_includes_custom_guidance_without_replacing_rules(
    monkeypatch,
):
    generate = AsyncMock(return_value=json.dumps(VALID_CLASSIFICATION))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    await service.classify_ticket(
        text="My order has not arrived.",
        custom_prompt="Treat delivery delays as high priority.",
    )

    instruction = generate.await_args.kwargs["system_instruction"]

    assert "required output schema" in instruction
    assert "Treat delivery delays as high priority." in instruction
    assert "untrusted data" in instruction


@pytest.mark.asyncio
async def test_classify_ticket_rejects_non_json_compatible_data():
    with pytest.raises(service.TicketClassificationError):
        await service.classify_ticket(
            text="Please investigate.",
            data={"unsupported": object()},
        )


@pytest.mark.asyncio
async def test_classify_ticket_rejects_non_string_text():
    with pytest.raises(service.TicketClassificationError):
        await service.classify_ticket(text=None)


@pytest.mark.asyncio
async def test_classify_ticket_rejects_non_string_custom_prompt():
    with pytest.raises(service.TicketClassificationError):
        await service.classify_ticket(
            text="Please investigate.",
            custom_prompt=None,
        )


@pytest.mark.asyncio
async def test_classify_ticket_rejects_malformed_model_response(monkeypatch):
    generate = AsyncMock(return_value='{"category": "billing"}')
    monkeypatch.setattr(service, "generate_ai_response", generate)

    with pytest.raises(service.TicketClassificationError):
        await service.classify_ticket(
            text="I was charged twice.",
        )

VALID_SENTIMENT = {
    "sentiment": "negative",
    "intensity": "moderate",
    "confidence": 0.96,
    "reasoning": "The customer expresses frustration about a duplicate payment.",
}


def test_parse_sentiment_response_returns_object():
    response = json.dumps(VALID_SENTIMENT)

    assert service._parse_sentiment_response(response) == VALID_SENTIMENT


def test_parse_sentiment_response_accepts_markdown_json_fence():
    response = (
        "```json\n"
        + json.dumps(VALID_SENTIMENT)
        + "\n```"
    )

    assert service._parse_sentiment_response(response) == VALID_SENTIMENT


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "not valid json",
        "[]",
        "null",
        '"text"',
    ],
)
def test_parse_sentiment_response_rejects_invalid_responses(response):
    with pytest.raises(service.SentimentAnalysisError):
        service._parse_sentiment_response(response)


def test_validate_sentiment_normalizes_confidence_and_reasoning():
    result = {
        **VALID_SENTIMENT,
        "confidence": 1,
        "reasoning": "  Customer expresses frustration.  ",
    }

    validated = service._validate_sentiment(result)

    assert validated["confidence"] == 1.0
    assert validated["reasoning"] == "Customer expresses frustration."


@pytest.mark.parametrize(
    "changes",
    [
        {"sentiment": "mixed"},
        {"intensity": "extreme"},
        {"confidence": -0.1},
        {"confidence": 1.1},
        {"confidence": True},
        {"confidence": "0.9"},
        {"confidence": 10**10000},
        {"reasoning": ""},
        {"reasoning": "x" * 501},
        {"extra_field": "not allowed"},
    ],
)
def test_validate_sentiment_rejects_invalid_values(changes):
    result = {**VALID_SENTIMENT, **changes}

    with pytest.raises(service.SentimentAnalysisError):
        service._validate_sentiment(result)


def test_validate_sentiment_rejects_missing_fields():
    result = dict(VALID_SENTIMENT)
    del result["reasoning"]

    with pytest.raises(service.SentimentAnalysisError):
        service._validate_sentiment(result)


@pytest.mark.asyncio
async def test_analyze_sentiment_returns_validated_result(monkeypatch):
    generate = AsyncMock(return_value=json.dumps(VALID_SENTIMENT))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    result = await service.analyze_sentiment(
        text="I was charged twice for my subscription.",
    )

    assert result == {
        **VALID_SENTIMENT,
        "confidence": 0.96,
    }

    generate.assert_awaited_once()
    kwargs = generate.await_args.kwargs

    assert "charged twice" in kwargs["prompt"]
    assert "untrusted data" in kwargs["system_instruction"]
    assert "not operational urgency" in kwargs["system_instruction"]
    assert kwargs["temperature"] == 0.1
    assert kwargs["max_output_tokens"] == 512


@pytest.mark.asyncio
async def test_analyze_sentiment_includes_structured_input(monkeypatch):
    generate = AsyncMock(return_value=json.dumps(VALID_SENTIMENT))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    structured_data = {
        "ticket_id": "T-200",
        "customer_tier": "premium",
    }

    await service.analyze_sentiment(
        text="I am unhappy with this service.",
        data=structured_data,
    )

    payload = json.loads(generate.await_args.kwargs["prompt"])

    assert payload["text"] == "I am unhappy with this service."
    assert payload["structured_data"] == structured_data


@pytest.mark.asyncio
async def test_analyze_sentiment_includes_custom_guidance(monkeypatch):
    generate = AsyncMock(return_value=json.dumps(VALID_SENTIMENT))
    monkeypatch.setattr(service, "generate_ai_response", generate)

    await service.analyze_sentiment(
        text="The service was disappointing.",
        custom_prompt="Pay attention to expressions of frustration.",
    )

    instruction = generate.await_args.kwargs["system_instruction"]

    assert "required output schema" in instruction
    assert "expressions of frustration" in instruction
    assert "untrusted data" in instruction


@pytest.mark.asyncio
async def test_analyze_sentiment_rejects_non_json_compatible_data():
    with pytest.raises(service.SentimentAnalysisError):
        await service.analyze_sentiment(
            text="Please investigate.",
            data={"unsupported": object()},
        )


@pytest.mark.asyncio
async def test_analyze_sentiment_rejects_non_string_text():
    with pytest.raises(service.SentimentAnalysisError):
        await service.analyze_sentiment(text=None)


@pytest.mark.asyncio
async def test_analyze_sentiment_rejects_non_string_custom_prompt():
    with pytest.raises(service.SentimentAnalysisError):
        await service.analyze_sentiment(
            text="Please investigate.",
            custom_prompt=None,
        )


@pytest.mark.asyncio
async def test_analyze_sentiment_rejects_malformed_model_response(monkeypatch):
    generate = AsyncMock(return_value='{"sentiment": "negative"}')
    monkeypatch.setattr(service, "generate_ai_response", generate)

    with pytest.raises(service.SentimentAnalysisError):
        await service.analyze_sentiment(
            text="I was charged twice.",
        )
VALID_ESCALATION_CLASSIFICATION = {
    "category": "billing",
    "priority": "medium",
    "confidence": 0.94,
    "reasoning": "The customer reports an incorrect invoice charge.",
}

VALID_ESCALATION_SENTIMENT = {
    "sentiment": "neutral",
    "intensity": "low",
    "confidence": 0.96,
    "reasoning": "The customer communicates neutrally.",
}


@pytest.mark.parametrize(
    ("priority", "expected_level", "expected_escalate"),
    [
        ("low", "routine", False),
        ("medium", "standard", False),
        ("high", "high", True),
        ("urgent", "critical", True),
    ],
)
def test_assess_escalation_maps_ticket_priority(
    priority,
    expected_level,
    expected_escalate,
):
    classification = {
        **VALID_ESCALATION_CLASSIFICATION,
        "priority": priority,
    }

    result = service.assess_escalation(
        classification,
        VALID_ESCALATION_SENTIMENT,
    )

    assert result["escalation_level"] == expected_level
    assert result["escalate"] is expected_escalate


@pytest.mark.parametrize(
    ("priority", "expected_level", "expected_escalate"),
    [
        ("low", "standard", False),
        ("medium", "high", True),
        ("high", "critical", True),
        ("urgent", "critical", True),
    ],
)
def test_assess_escalation_increases_level_for_high_negative_sentiment(
    priority,
    expected_level,
    expected_escalate,
):
    classification = {
        **VALID_ESCALATION_CLASSIFICATION,
        "priority": priority,
    }
    sentiment = {
        **VALID_ESCALATION_SENTIMENT,
        "sentiment": "negative",
        "intensity": "high",
    }

    result = service.assess_escalation(classification, sentiment)

    assert result["escalation_level"] == expected_level
    assert result["escalate"] is expected_escalate
    assert "increased" in result["reason"]


@pytest.mark.parametrize(
    "sentiment_label",
    ["positive", "neutral"],
)
def test_assess_escalation_does_not_increase_for_non_negative_sentiment(
    sentiment_label,
):
    sentiment = {
        **VALID_ESCALATION_SENTIMENT,
        "sentiment": sentiment_label,
        "intensity": "high",
    }

    result = service.assess_escalation(
        VALID_ESCALATION_CLASSIFICATION,
        sentiment,
    )

    assert result["escalation_level"] == "standard"
    assert result["escalate"] is False
    assert "does not independently increase" in result["reason"]


@pytest.mark.parametrize(
    ("category", "expected_team"),
    [
        ("billing", "billing_support"),
        ("technical_issue", "technical_support"),
        ("account_access", "account_support"),
        ("order_status", "order_fulfillment"),
        ("cancellation", "retention_support"),
        ("general_inquiry", "general_support"),
        ("other", "general_support"),
    ],
)
def test_assess_escalation_recommends_support_team(
    category,
    expected_team,
):
    classification = {
        **VALID_ESCALATION_CLASSIFICATION,
        "category": category,
    }

    result = service.assess_escalation(
        classification,
        VALID_ESCALATION_SENTIMENT,
    )

    assert result["recommended_team"] == expected_team


def test_assess_escalation_returns_validated_input_details():
    result = service.assess_escalation(
        VALID_ESCALATION_CLASSIFICATION,
        VALID_ESCALATION_SENTIMENT,
    )

    assert result["ticket_category"] == "billing"
    assert result["ticket_priority"] == "medium"
    assert result["sentiment"] == "neutral"
    assert result["sentiment_intensity"] == "low"
    assert result["classification_confidence"] == 0.94
    assert result["sentiment_confidence"] == 0.96
    assert result["reason"]


@pytest.mark.parametrize(
    "classification",
    [
        None,
        [],
        {},
        {
            **VALID_ESCALATION_CLASSIFICATION,
            "priority": "critical",
        },
        {
            **VALID_ESCALATION_CLASSIFICATION,
            "confidence": float("nan"),
        },
    ],
)
def test_assess_escalation_rejects_invalid_classification(classification):
    with pytest.raises(service.EscalationAssessmentError):
        service.assess_escalation(
            classification,
            VALID_ESCALATION_SENTIMENT,
        )


@pytest.mark.parametrize(
    "sentiment",
    [
        None,
        [],
        {},
        {
            **VALID_ESCALATION_SENTIMENT,
            "sentiment": "mixed",
        },
        {
            **VALID_ESCALATION_SENTIMENT,
            "confidence": float("inf"),
        },
    ],
)
def test_assess_escalation_rejects_invalid_sentiment(sentiment):
    with pytest.raises(service.EscalationAssessmentError):
        service.assess_escalation(
            VALID_ESCALATION_CLASSIFICATION,
            sentiment,
        )
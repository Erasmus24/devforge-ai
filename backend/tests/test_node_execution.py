import pytest
from unittest.mock import AsyncMock, patch

from app.services.visual_workflow_service import (
    WorkflowValidationError,
    execute_node_with_context,
)

from app.services.customer_support_service import TicketClassificationError

from app.services.node_execution import (
    NodeExecutionContext,
    NodeExecutionOutput,
)


def test_execution_context_accepts_text_input():
    context = NodeExecutionContext(text="Process this ticket.")

    assert context.text == "Process this ticket."
    assert context.data is None
    assert context.has_data is False


def test_execution_context_accepts_structured_input():
    data = {
        "ticket_id": 42,
        "priority": "high",
    }

    context = NodeExecutionContext(
        text="Incoming support ticket",
        data=data,
        has_data=True,
    )

    assert context.text == "Incoming support ticket"
    assert context.data == data
    assert context.has_data is True


def test_execution_context_preserves_explicit_null_data():
    context = NodeExecutionContext(
        text="",
        data=None,
        has_data=True,
    )

    assert context.data is None
    assert context.has_data is True


def test_execution_output_accepts_text_only():
    output = NodeExecutionOutput(text="Ticket processed.")

    assert output.text == "Ticket processed."
    assert output.data is None
    assert output.has_data is False


def test_execution_output_accepts_structured_data():
    data = {
        "category": "billing",
        "confidence": 0.97,
    }

    output = NodeExecutionOutput(
        text="Ticket classified.",
        data=data,
        has_data=True,
    )

    assert output.text == "Ticket classified."
    assert output.data == data
    assert output.has_data is True


def test_execution_output_preserves_explicit_null_data():
    output = NodeExecutionOutput(
        text="Completed.",
        data=None,
        has_data=True,
    )

    assert output.data is None
    assert output.has_data is True


def test_execution_contracts_are_immutable():
    context = NodeExecutionContext(text="Input")
    output = NodeExecutionOutput(text="Output")

    with pytest.raises((AttributeError, TypeError)):
        context.text = "Changed"

    with pytest.raises((AttributeError, TypeError)):
        output.text = "Changed"

@pytest.mark.asyncio
async def test_context_adapter_preserves_explicit_null_structured_data():
    node = {
        "id": "trigger-1",
        "data": {"category": "trigger"},
    }
    context = NodeExecutionContext(
        text="Incoming event",
        data=None,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.execute_node",
        new_callable=AsyncMock,
        return_value="Incoming event",
    ) as execute_mock:
        output = await execute_node_with_context(node, context)

    execute_mock.assert_awaited_once_with(
        node=node,
        incoming_text="Incoming event",
    )
    assert output.text == "Incoming event"
    assert output.data is None
    assert output.has_data is True


@pytest.mark.asyncio
async def test_context_adapter_rejects_structured_input_for_text_only_node():
    node = {
        "id": "gemini-1",
        "data": {"category": "gemini"},
    }
    context = NodeExecutionContext(
        text='{"ticket_id": 42}',
        data={"ticket_id": 42},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.execute_node",
        new_callable=AsyncMock,
    ) as execute_mock:
        with pytest.raises(
            WorkflowValidationError,
            match="does not accept structured input",
        ):
            await execute_node_with_context(node, context)

    execute_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_context_adapter_delegates_text_to_legacy_dispatcher():
    node = {
        "id": "gemini-1",
        "data": {"category": "gemini"},
    }
    context = NodeExecutionContext(text="Summarise this ticket.")

    with patch(
        "app.services.visual_workflow_service.execute_node",
        new_callable=AsyncMock,
        return_value="Ticket summary",
    ) as execute_mock:
        output = await execute_node_with_context(node, context)

    execute_mock.assert_awaited_once_with(
        node=node,
        incoming_text="Summarise this ticket.",
    )
    assert output.text == "Ticket summary"
    assert output.data is None
    assert output.has_data is False

@pytest.mark.asyncio
async def test_ticket_classifier_accepts_text_input_and_returns_structured_output():
    node = {
        "id": "ticket-1",
        "data": {"category": "ticket_classification"},
    }
    context = NodeExecutionContext(
        text="I was charged twice for my subscription."
    )
    classification = {
        "category": "billing",
        "priority": "high",
        "confidence": 0.97,
        "reasoning": "The customer reports a duplicate charge.",
    }

    with patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
        return_value=classification,
    ) as classify_mock:
        output = await execute_node_with_context(node, context)

    classify_mock.assert_awaited_once_with(
        text="I was charged twice for my subscription.",
        data=None,
        custom_prompt="",
    )
    assert output.data == classification
    assert output.has_data is True
    assert "billing" in output.text
    assert "high priority" in output.text


@pytest.mark.asyncio
async def test_ticket_classifier_forwards_structured_input_and_custom_prompt():
    node = {
        "id": "ticket-2",
        "data": {
            "category": "ticket_classification",
            "prompt": "  Consider the customer's account context.  ",
        },
    }
    structured_data = {
        "ticket_id": 42,
        "customer_tier": "premium",
    }
    context = NodeExecutionContext(
        text="I cannot access my account.",
        data=structured_data,
        has_data=True,
    )
    classification = {
        "category": "account_access",
        "priority": "high",
        "confidence": 0.91,
        "reasoning": "The customer cannot access their account.",
    }

    with patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
        return_value=classification,
    ) as classify_mock:
        output = await execute_node_with_context(node, context)

    classify_mock.assert_awaited_once_with(
        text="I cannot access my account.",
        data=structured_data,
        custom_prompt="Consider the customer's account context.",
    )
    assert output.data == classification
    assert output.has_data is True


@pytest.mark.asyncio
async def test_ticket_classifier_maps_classification_error_to_workflow_error():
    from app.services.customer_support_service import TicketClassificationError

    node = {
        "id": "ticket-3",
        "data": {"category": "ticket_classification"},
    }
    context = NodeExecutionContext(text="Please investigate my invoice.")

    with patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
        side_effect=TicketClassificationError("Invalid model response."),
    ) as classify_mock:
        with pytest.raises(
            WorkflowValidationError,
            match="Ticket classification failed",
        ):
            await execute_node_with_context(node, context)

    classify_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_ticket_classifier_rejects_oversized_input_before_classification():
    node = {
        "id": "ticket-4",
        "data": {"category": "ticket_classification"},
    }
    context = NodeExecutionContext(text="x" * 12001)

    with patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
    ) as classify_mock:
        with pytest.raises(
            WorkflowValidationError,
            match="maximum allowed length",
        ):
            await execute_node_with_context(node, context)

    classify_mock.assert_not_awaited()

@pytest.mark.asyncio
async def test_sentiment_analysis_accepts_text_input_and_returns_structured_output():
    node = {
        "id": "sentiment-1",
        "data": {"category": "sentiment_analysis"},
    }
    context = NodeExecutionContext(
        text="I am frustrated because I was charged twice."
    )
    sentiment = {
        "sentiment": "negative",
        "intensity": "moderate",
        "confidence": 0.96,
        "reasoning": "The customer expresses frustration about a duplicate payment.",
    }

    with patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
        return_value=sentiment,
    ) as sentiment_mock:
        output = await execute_node_with_context(node, context)

    sentiment_mock.assert_awaited_once_with(
        text="I am frustrated because I was charged twice.",
        data=None,
        custom_prompt="",
    )
    assert output.data == sentiment
    assert output.has_data is True
    assert "negative" in output.text
    assert "moderate intensity" in output.text


@pytest.mark.asyncio
async def test_sentiment_analysis_forwards_structured_input_and_custom_prompt():
    node = {
        "id": "sentiment-2",
        "data": {
            "category": "sentiment_analysis",
            "prompt": "  Consider the customer's wording carefully.  ",
        },
    }
    structured_data = {
        "ticket_id": 42,
        "customer_tier": "premium",
    }
    context = NodeExecutionContext(
        text="I cannot access my account.",
        data=structured_data,
        has_data=True,
    )
    sentiment = {
        "sentiment": "negative",
        "intensity": "high",
        "confidence": 0.91,
        "reasoning": "The customer expresses strong frustration.",
    }

    with patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
        return_value=sentiment,
    ) as sentiment_mock:
        output = await execute_node_with_context(node, context)

    sentiment_mock.assert_awaited_once_with(
        text="I cannot access my account.",
        data=structured_data,
        custom_prompt="Consider the customer's wording carefully.",
    )
    assert output.data == sentiment
    assert output.has_data is True


@pytest.mark.asyncio
async def test_sentiment_analysis_maps_service_error_to_workflow_error():
    from app.services.customer_support_service import SentimentAnalysisError

    node = {
        "id": "sentiment-3",
        "data": {"category": "sentiment_analysis"},
    }
    context = NodeExecutionContext(text="Please investigate my invoice.")

    with patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
        side_effect=SentimentAnalysisError("Invalid model response."),
    ) as sentiment_mock:
        with pytest.raises(
            WorkflowValidationError,
            match="Sentiment analysis failed",
        ):
            await execute_node_with_context(node, context)

    sentiment_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_sentiment_analysis_rejects_oversized_input_before_analysis():
    node = {
        "id": "sentiment-4",
        "data": {"category": "sentiment_analysis"},
    }
    context = NodeExecutionContext(text="x" * 12001)

    with patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
    ) as sentiment_mock:
        with pytest.raises(
            WorkflowValidationError,
            match="maximum allowed length",
        ):
            await execute_node_with_context(node, context)

    sentiment_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_escalation_assessment_combines_classification_and_sentiment():
    node = {
        "id": "escalation-1",
        "data": {"category": "escalation_assessment"},
    }
    classification = {
        "category": "billing",
        "priority": "high",
        "confidence": 0.97,
        "reasoning": "The customer reports a duplicate payment.",
    }
    sentiment = {
        "sentiment": "negative",
        "intensity": "high",
        "confidence": 0.96,
        "reasoning": "The customer expresses strong frustration.",
    }
    context = NodeExecutionContext(
        text="Ticket classification and sentiment results.",
        data={
            "arbitrary-parent-A": classification,
            "arbitrary-parent-B": sentiment,
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
    ) as classify_mock, patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
    ) as sentiment_mock:
        output = await execute_node_with_context(node, context)

    classify_mock.assert_not_awaited()
    sentiment_mock.assert_not_awaited()

    assert output.has_data is True
    assert output.data["escalation_level"] == "critical"
    assert output.data["escalate"] is True
    assert output.data["recommended_team"] == "billing_support"
    assert output.data["ticket_category"] == "billing"
    assert output.data["ticket_priority"] == "high"
    assert output.data["sentiment"] == "negative"
    assert output.data["sentiment_intensity"] == "high"
    assert output.data["classification_confidence"] == 0.97
    assert output.data["sentiment_confidence"] == 0.96
    assert "Escalation level: critical" in output.text
    assert "Recommended team: billing_support" in output.text


@pytest.mark.parametrize(
    "context",
    [
        NodeExecutionContext(text="No structured inputs."),
        NodeExecutionContext(
            text="Invalid structured input.",
            data=["not", "an", "object"],
            has_data=True,
        ),
    ],
)
@pytest.mark.asyncio
async def test_escalation_assessment_rejects_missing_or_non_object_input(
    context,
):
    node = {
        "id": "escalation-2",
        "data": {"category": "escalation_assessment"},
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured outputs",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.parametrize(
    "structured_data, expected_error",
    [
        (
            {},
            "exactly one Ticket Classification result",
        ),
        (
            {
                "classification": {
                    "category": "billing",
                    "priority": "high",
                    "confidence": 0.97,
                    "reasoning": "Duplicate payment.",
                },
            },
            "exactly one Sentiment Analysis result",
        ),
        (
            {
                "sentiment": {
                    "sentiment": "negative",
                    "intensity": "high",
                    "confidence": 0.96,
                    "reasoning": "Customer is frustrated.",
                },
            },
            "exactly one Ticket Classification result",
        ),
        (
            {
                "classification-A": {
                    "category": "billing",
                    "priority": "high",
                    "confidence": 0.97,
                    "reasoning": "Duplicate payment.",
                },
                "classification-B": {
                    "category": "technical_issue",
                    "priority": "medium",
                    "confidence": 0.90,
                    "reasoning": "Technical issue.",
                },
                "sentiment": {
                    "sentiment": "negative",
                    "intensity": "high",
                    "confidence": 0.96,
                    "reasoning": "Customer is frustrated.",
                },
            },
            "exactly one Ticket Classification result",
        ),
        (
            {
                "classification": {
                    "category": "billing",
                    "priority": "high",
                    "confidence": 0.97,
                    "reasoning": "Duplicate payment.",
                },
                "sentiment": {
                    "sentiment": "negative",
                    "intensity": "high",
                    "confidence": 0.96,
                    "reasoning": "Customer is frustrated.",
                },
                "unexpected": {"value": "unrecognised"},
            },
            "unrecognized structured inputs",
        ),
        (
            {
                "classification": {
                    "category": "billing",
                    "priority": "immediate",
                    "confidence": 0.97,
                    "reasoning": "Duplicate payment.",
                },
                "sentiment": {
                    "sentiment": "negative",
                    "intensity": "high",
                    "confidence": 0.96,
                    "reasoning": "Customer is frustrated.",
                },
            },
            "Invalid ticket classification",
        ),
        (
            {
                "classification": {
                    "category": "billing",
                    "priority": "high",
                    "confidence": 0.97,
                    "reasoning": "Duplicate payment.",
                },
                "sentiment": {
                    "sentiment": "negative",
                    "intensity": "extreme",
                    "confidence": 0.96,
                    "reasoning": "Customer is frustrated.",
                },
            },
            "Invalid customer sentiment",
        ),
    ],
)
@pytest.mark.asyncio
async def test_escalation_assessment_rejects_invalid_parent_outputs(
    structured_data,
    expected_error,
):
    node = {
        "id": "escalation-3",
        "data": {"category": "escalation_assessment"},
    }
    context = NodeExecutionContext(
        text="Combined parent outputs.",
        data=structured_data,
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match=expected_error,
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_escalation_assessment_rejects_ambiguous_structured_input():
    node = {
        "id": "escalation-4",
        "data": {"category": "escalation_assessment"},
    }
    ambiguous_result = {
        "category": "billing",
        "priority": "high",
        "sentiment": "negative",
        "intensity": "high",
        "confidence": 0.97,
        "reasoning": "Combined classification and sentiment.",
    }
    context = NodeExecutionContext(
        text="Ambiguous parent output.",
        data={
            "ambiguous-parent": ambiguous_result,
        },
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="ambiguous structured input",
    ):
        await execute_node_with_context(node, context)
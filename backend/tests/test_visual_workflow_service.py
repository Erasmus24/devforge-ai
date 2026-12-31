
import pytest

from unittest.mock import AsyncMock, patch

from app.services.visual_workflow_service import (
    WorkflowValidationError,
    validate_workflow,
    get_execution_order,
    execute_node,
    execute_node_with_context,
    execute_visual_workflow,
)
from app.services.node_execution import NodeExecutionContext


def make_nodes():
    return [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "coding-1",
            "type": "workflow",
            "data": {"category": "coding"},
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]


def make_edges():
    return [
        {
            "id": "e1",
            "source": "start-1",
            "target": "coding-1",
        },
        {
            "id": "e2",
            "source": "coding-1",
            "target": "output-1",
        },
    ]


def test_valid_workflow():
    validate_workflow(make_nodes(), make_edges())


def test_execution_order():
    order = get_execution_order(make_nodes(), make_edges())

    assert order == [
        "start-1",
        "coding-1",
        "output-1",
    ]


def test_duplicate_node_ids_rejected():
    nodes = make_nodes()
    nodes.append(nodes[1].copy())

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_unsupported_category_rejected():
    nodes = make_nodes()
    nodes[1]["data"]["category"] = "unknown"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_missing_trigger_rejected():
    nodes = make_nodes()
    nodes[0]["data"]["category"] = "coding"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_missing_output_rejected():
    nodes = make_nodes()
    nodes[2]["data"]["category"] = "coding"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_missing_edge_endpoint_rejected():
    edges = make_edges()
    edges[0]["target"] = "missing-node"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(make_nodes(), edges)


def test_cycle_rejected():
    edges = make_edges()
    edges.append({
        "id": "e3",
        "source": "output-1",
        "target": "coding-1",
    })

    with pytest.raises(WorkflowValidationError):
        validate_workflow(make_nodes(), edges)


def test_disconnected_node_rejected():
    nodes = make_nodes()
    nodes.append({
        "id": "debug-1",
        "type": "workflow",
        "data": {"category": "debugging"},
    })

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_condition_without_value_rejected():
    nodes = make_nodes()
    nodes[1]["data"]["category"] = "condition"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_required_condition_value_set_to_none_rejected():
    nodes = make_nodes()
    nodes[1]["data"]["category"] = "condition"
    nodes[1]["data"]["condition_value"] = None

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


def test_invalid_prompt_type_rejected():
    nodes = make_nodes()
    nodes[1]["data"]["prompt"] = ["invalid"]

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, make_edges())


@pytest.mark.asyncio
async def test_trigger_node_passes_input_through():
    result = await execute_node(
        {
            "id": "start-1",
            "data": {"category": "trigger"},
        },
        "Build an API",
    )

    assert result == "Build an API"


@pytest.mark.asyncio
async def test_output_node_passes_input_through():
    result = await execute_node(
        {
            "id": "output-1",
            "data": {"category": "output"},
        },
        "Generated result",
    )

    assert result == "Generated result"


@pytest.mark.asyncio
async def test_condition_node_passes_matching_input():
    result = await execute_node(
        {
            "id": "condition-1",
            "data": {
                "category": "condition",
                "condition_value": "success",
            },
        },
        "Operation completed successfully",
    )

    assert result == "Operation completed successfully"


@pytest.mark.asyncio
async def test_condition_node_rejects_non_matching_input():
    with pytest.raises(WorkflowValidationError):
        await execute_node(
            {
                "id": "condition-1",
                "data": {
                    "category": "condition",
                    "condition_value": "success",
                },
            },
            "Operation failed",
        )


@pytest.mark.asyncio
async def test_gemini_node_calls_llm():
    with patch(
        "app.services.visual_workflow_service.generate_ai_response",
        new_callable=AsyncMock,
    ) as mock_llm:
        mock_llm.return_value = "Generated response"

        result = await execute_node(
            {
                "id": "gemini-1",
                "data": {
                    "category": "gemini",
                    "prompt": "Summarise this",
                },
            },
            "Project information",
        )

        assert result == "Generated response"
        mock_llm.assert_awaited_once()


@pytest.mark.asyncio
async def test_coding_node_calls_coding_agent():
    with patch(
        "app.services.visual_workflow_service.run_coding_agent",
        new_callable=AsyncMock,
    ) as mock_agent:
        mock_agent.return_value = "Generated code"

        result = await execute_node(
            {
                "id": "coding-1",
                "data": {"category": "coding"},
            },
            "Create a Python function",
        )

        assert result == "Generated code"
        mock_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_debugging_node_calls_debugging_agent():
    with patch(
        "app.services.visual_workflow_service.run_debugging_agent",
        new_callable=AsyncMock,
    ) as mock_agent:
        mock_agent.return_value = "Bug fixed"

        result = await execute_node(
            {
                "id": "debug-1",
                "data": {"category": "debugging"},
            },
            "Find the bug",
        )

        assert result == "Bug fixed"
        mock_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_testing_node_calls_testing_agent():
    with patch(
        "app.services.visual_workflow_service.run_testing_agent",
        new_callable=AsyncMock,
    ) as mock_agent:
        mock_agent.return_value = "Tests generated"

        result = await execute_node(
            {
                "id": "testing-1",
                "data": {"category": "testing"},
            },
            "Write unit tests",
        )

        assert result == "Tests generated"
        mock_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_review_node_calls_review_agent():
    with patch(
        "app.services.visual_workflow_service.run_code_review_agent",
        new_callable=AsyncMock,
    ) as mock_agent:
        mock_agent.return_value = "Review completed"

        result = await execute_node(
            {
                "id": "review-1",
                "data": {"category": "review"},
            },
            "Review this code",
        )

        assert result == "Review completed"
        mock_agent.assert_awaited_once()


def make_branching_workflow():
    nodes = [
        {"id": "start-1", "type": "workflow", "data": {"category": "trigger"}},
        {
            "id": "condition-1",
            "type": "workflow",
            "data": {
                "category": "condition",
                "condition_value": "approved",
            },
        },
        {"id": "true-1", "type": "workflow", "data": {"category": "coding"}},
        {"id": "false-1", "type": "workflow", "data": {"category": "debugging"}},
        {"id": "output-1", "type": "workflow", "data": {"category": "output"}},
    ]

    edges = [
        {"id": "e1", "source": "start-1", "target": "condition-1"},
        {
            "id": "e2",
            "source": "condition-1",
            "sourceHandle": "true",
            "target": "true-1",
        },
        {
            "id": "e3",
            "source": "condition-1",
            "sourceHandle": "false",
            "target": "false-1",
        },
        {"id": "e4", "source": "true-1", "target": "output-1"},
        {"id": "e5", "source": "false-1", "target": "output-1"},
    ]

    return nodes, edges


def test_condition_accepts_true_and_false_source_handles():
    nodes, edges = make_branching_workflow()

    validate_workflow(nodes, edges)


def test_condition_rejects_unknown_source_handle():
    nodes, edges = make_branching_workflow()
    edges[1]["sourceHandle"] = "maybe"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, edges)


def test_non_condition_node_rejects_named_source_handle():
    nodes, edges = make_branching_workflow()
    edges[0]["sourceHandle"] = "true"

    with pytest.raises(WorkflowValidationError):
        validate_workflow(nodes, edges)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_text", "expected_branch", "skipped_node"),
    [
        ("The request is approved.", "true", "false-1"),
        ("The request was rejected.", "false", "true-1"),
    ],
)
async def test_visual_workflow_executes_only_selected_condition_branch(
    input_text,
    expected_branch,
    skipped_node,
):
    nodes, edges = make_branching_workflow()
    workflow = {
        "workflow_id": "workflow-1",
        "nodes": nodes,
        "edges": edges,
    }

    async def fake_execute_node(node, incoming_text):
        return f"{node['id']} processed: {incoming_text}"

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-1",
    ), patch(
        "app.services.visual_workflow_service.execute_node",
        new_callable=AsyncMock,
        side_effect=fake_execute_node,
    ) as mock_execute:
        result = await execute_visual_workflow(
            workflow_id="workflow-1",
            input_text=input_text,
        )

    executed_node_ids = [
        call.kwargs["node"]["id"]
        for call in mock_execute.await_args_list
    ]

    assert result["status"] == "completed"
    assert expected_branch == (
        "true" if "approved" in input_text.lower() else "false"
    )
    selected_node = "true-1" if expected_branch == "true" else "false-1"
    assert selected_node in executed_node_ids
    assert skipped_node not in executed_node_ids
    assert "output-1" in executed_node_ids

    condition_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "condition-1"
    )
    assert condition_result["selected_branch"] == expected_branch

    skipped_result = next(
        item for item in result["node_results"]
        if item["node_id"] == skipped_node
    )
    assert skipped_result["status"] == "skipped"

    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )
    assert output_result["status"] == "completed"

def test_validate_workflow_rejects_mixed_condition_output_handles():
    nodes, edges = make_branching_workflow()

    edges.append({
        "id": "e6",
        "source": "condition-1",
        "target": "output-1",
    })

    with pytest.raises(
        WorkflowValidationError,
        match="cannot mix named and unnamed output handles",
    ):
        validate_workflow(nodes, edges)

@pytest.mark.asyncio
async def test_visual_workflow_serializes_structured_data_for_text_only_ai_node():
    nodes = [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "gemini-1",
            "type": "workflow",
            "data": {
                "category": "gemini",
                "prompt": "Summarise this customer.",
            },
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]
    edges = [
        {"id": "e1", "source": "start-1", "target": "gemini-1"},
        {"id": "e2", "source": "gemini-1", "target": "output-1"},
    ]
    workflow = {
        "workflow_id": "workflow-ai-structured",
        "nodes": nodes,
        "edges": edges,
    }
    customer_data = {
        "customer": {"id": 42, "name": "Ada"},
        "priority": "high",
    }

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-ai-structured",
    ), patch(
        "app.services.visual_workflow_service.generate_ai_response",
        new_callable=AsyncMock,
        return_value="Customer Ada has high priority.",
    ) as mock_llm:
        result = await execute_visual_workflow(
            workflow_id="workflow-ai-structured",
            input_text=None,
            input_data=customer_data,
        )

    expected_ai_input = (
        '{"customer":{"id":42,"name":"Ada"},"priority":"high"}'
    )

    mock_llm.assert_awaited_once()
    assert mock_llm.await_args.kwargs["prompt"] == (
        "Summarise this customer.\n\n"
        f"Input:\n{expected_ai_input}"
    )

    trigger_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "start-1"
    )
    gemini_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "gemini-1"
    )
    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )

    assert result["status"] == "completed"
    assert trigger_result["output_data"] == customer_data
    assert trigger_result["has_output_data"] is True

    assert gemini_result["output"] == (
        "Customer Ada has high priority."
    )
    assert gemini_result["output_data"] is None
    assert gemini_result["has_output_data"] is False

    assert output_result["output"] == (
        "Customer Ada has high priority."
    )
    assert output_result["output_data"] is None
    assert output_result["has_output_data"] is False

    assert result["output"] == "Customer Ada has high priority."
    assert result["has_output_data"] is False

@pytest.mark.asyncio
async def test_visual_workflow_preserves_structured_data_from_trigger_to_output():
    nodes = [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]
    edges = [
        {"id": "e1", "source": "start-1", "target": "output-1"},
    ]
    workflow = {
        "workflow_id": "workflow-1",
        "nodes": nodes,
        "edges": edges,
    }
    structured_data = {
        "customer": {"id": 42, "name": "Ada"},
        "active": True,
        "tags": ["priority", "new"],
    }

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-1",
    ):
        result = await execute_visual_workflow(
            workflow_id="workflow-1",
            input_text=None,
            input_data=structured_data,
        )

    trigger_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "start-1"
    )
    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )

    assert result["status"] == "completed"
    assert trigger_result["output_data"] == structured_data
    assert output_result["output_data"] == structured_data
    assert result["output_data"] == structured_data

@pytest.mark.asyncio
async def test_visual_workflow_preserves_explicit_null_structured_data():
    nodes = [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]
    edges = [
        {"id": "e1", "source": "start-1", "target": "output-1"},
    ]
    workflow = {
        "workflow_id": "workflow-1",
        "nodes": nodes,
        "edges": edges,
    }

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-1",
    ):
        result = await execute_visual_workflow(
            workflow_id="workflow-1",
            input_data=None,
        )

    trigger_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "start-1"
    )
    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )

    assert trigger_result["output_data"] is None
    assert trigger_result["has_output_data"] is True
    assert output_result["output_data"] is None
    assert output_result["has_output_data"] is True
    assert result["output_data"] is None
    assert result["has_output_data"] is True

@pytest.mark.asyncio
async def test_visual_workflow_passes_ticket_classification_to_output():
    nodes = [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "ticket-1",
            "type": "workflow",
            "data": {"category": "ticket_classification"},
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]
    edges = [
        {"id": "e1", "source": "start-1", "target": "ticket-1"},
        {"id": "e2", "source": "ticket-1", "target": "output-1"},
    ]
    workflow = {
        "workflow_id": "workflow-ticket-classification",
        "nodes": nodes,
        "edges": edges,
    }
    ticket_data = {
        "ticket_id": 42,
        "customer": "Ada",
        "message": "I was charged twice for my subscription.",
    }
    classification = {
        "category": "billing",
        "priority": "high",
        "confidence": 0.97,
        "reasoning": "The customer reports a duplicate charge.",
    }

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-ticket-classification",
    ), patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
        return_value=classification,
    ) as classify_mock:
        result = await execute_visual_workflow(
            workflow_id="workflow-ticket-classification",
            input_text=None,
            input_data=ticket_data,
        )

    classify_mock.assert_awaited_once()
    assert classify_mock.await_args.kwargs["data"] == ticket_data
    assert classify_mock.await_args.kwargs["text"] == (
        '{"ticket_id":42,"customer":"Ada",'
        '"message":"I was charged twice for my subscription."}'
    )

    trigger_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "start-1"
    )
    ticket_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "ticket-1"
    )
    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )

    assert result["status"] == "completed"

    assert trigger_result["output_data"] == ticket_data
    assert trigger_result["has_output_data"] is True

    assert ticket_result["output_data"] == classification
    assert ticket_result["has_output_data"] is True
    assert "billing" in ticket_result["output"]
    assert "high priority" in ticket_result["output"]

    assert output_result["output_data"] == classification
    assert output_result["has_output_data"] is True
    assert output_result["output"] == ticket_result["output"]

    assert result["output_data"] == classification
    assert result["has_output_data"] is True
@pytest.mark.asyncio
async def test_visual_workflow_passes_sentiment_analysis_to_output():
    nodes = [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "sentiment-1",
            "type": "workflow",
            "data": {"category": "sentiment_analysis"},
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]
    edges = [
        {"id": "e1", "source": "start-1", "target": "sentiment-1"},
        {"id": "e2", "source": "sentiment-1", "target": "output-1"},
    ]
    workflow = {
        "workflow_id": "workflow-sentiment-analysis",
        "nodes": nodes,
        "edges": edges,
    }
    ticket_data = {
        "ticket_id": 84,
        "customer": "Ada",
        "message": "I am extremely frustrated about the duplicate payment.",
    }
    sentiment = {
        "sentiment": "negative",
        "intensity": "high",
        "confidence": 0.96,
        "reasoning": "The customer expresses strong frustration about a duplicate payment.",
    }

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-sentiment-analysis",
    ), patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
        return_value=sentiment,
    ) as sentiment_mock:
        result = await execute_visual_workflow(
            workflow_id="workflow-sentiment-analysis",
            input_text=None,
            input_data=ticket_data,
        )

    sentiment_mock.assert_awaited_once()
    assert sentiment_mock.await_args.kwargs["data"] == ticket_data
    assert sentiment_mock.await_args.kwargs["text"] == (
        '{"ticket_id":84,"customer":"Ada","message":"I am extremely frustrated about the duplicate payment."}'
    )

    trigger_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "start-1"
    )
    sentiment_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "sentiment-1"
    )
    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )

    assert result["status"] == "completed"
    assert trigger_result["output_data"] == ticket_data
    assert trigger_result["has_output_data"] is True
    assert sentiment_result["output_data"] == sentiment
    assert sentiment_result["has_output_data"] is True
    assert "negative" in sentiment_result["output"]
    assert "high intensity" in sentiment_result["output"]
    assert output_result["output_data"] == sentiment
    assert output_result["has_output_data"] is True
    assert output_result["output"] == sentiment_result["output"]

    assert result["output_data"] == sentiment
    assert result["has_output_data"] is True


@pytest.mark.asyncio
async def test_visual_workflow_combines_classification_and_sentiment_for_escalation():
    nodes = [
        {
            "id": "start-1",
            "type": "workflow",
            "data": {"category": "trigger"},
        },
        {
            "id": "ticket-1",
            "type": "workflow",
            "data": {"category": "ticket_classification"},
        },
        {
            "id": "sentiment-1",
            "type": "workflow",
            "data": {"category": "sentiment_analysis"},
        },
        {
            "id": "escalation-1",
            "type": "workflow",
            "data": {"category": "escalation_assessment"},
        },
        {
            "id": "output-1",
            "type": "workflow",
            "data": {"category": "output"},
        },
    ]
    edges = [
        {"id": "e1", "source": "start-1", "target": "ticket-1"},
        {"id": "e2", "source": "start-1", "target": "sentiment-1"},
        {"id": "e3", "source": "ticket-1", "target": "escalation-1"},
        {"id": "e4", "source": "sentiment-1", "target": "escalation-1"},
        {"id": "e5", "source": "escalation-1", "target": "output-1"},
    ]
    workflow = {
        "workflow_id": "workflow-escalation-assessment",
        "nodes": nodes,
        "edges": edges,
    }
    ticket_data = {
        "ticket_id": 42,
        "customer": "Ada",
        "message": "I am extremely frustrated about being charged twice.",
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

    with patch(
        "app.services.visual_workflow_service.get_visual_workflow",
        return_value=workflow,
    ), patch(
        "app.services.visual_workflow_service.save_visual_workflow_run",
        return_value="run-escalation-assessment",
    ), patch(
        "app.services.visual_workflow_service.classify_ticket",
        new_callable=AsyncMock,
        return_value=classification,
    ) as classify_mock, patch(
        "app.services.visual_workflow_service.analyze_sentiment",
        new_callable=AsyncMock,
        return_value=sentiment,
    ) as sentiment_mock:
        result = await execute_visual_workflow(
            workflow_id="workflow-escalation-assessment",
            input_text=None,
            input_data=ticket_data,
        )

    classify_mock.assert_awaited_once()
    sentiment_mock.assert_awaited_once()

    assert classify_mock.await_args.kwargs["data"] == ticket_data
    assert sentiment_mock.await_args.kwargs["data"] == ticket_data

    trigger_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "start-1"
    )
    ticket_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "ticket-1"
    )
    sentiment_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "sentiment-1"
    )
    escalation_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "escalation-1"
    )
    output_result = next(
        item for item in result["node_results"]
        if item["node_id"] == "output-1"
    )

    expected_assessment = {
        "escalation_level": "critical",
        "escalate": True,
        "recommended_team": "billing_support",
        "reason": (
            "High ticket priority was increased one escalation level "
            "because the customer expresses high-intensity negative sentiment."
        ),
        "ticket_category": "billing",
        "ticket_priority": "high",
        "sentiment": "negative",
        "sentiment_intensity": "high",
        "classification_confidence": 0.97,
        "sentiment_confidence": 0.96,
    }

    assert result["status"] == "completed"

    assert trigger_result["output_data"] == ticket_data
    assert trigger_result["has_output_data"] is True

    assert ticket_result["output_data"] == classification
    assert ticket_result["has_output_data"] is True

    assert sentiment_result["output_data"] == sentiment
    assert sentiment_result["has_output_data"] is True

    assert escalation_result["output_data"] == expected_assessment
    assert escalation_result["has_output_data"] is True
    assert "Escalation level: critical" in escalation_result["output"]
    assert "Recommended team: billing_support" in escalation_result["output"]

    assert output_result["output_data"] == expected_assessment
    assert output_result["has_output_data"] is True
    assert output_result["output"] == escalation_result["output"]

    assert result["output_data"] == expected_assessment
    assert result["has_output_data"] is True


@pytest.mark.asyncio
async def test_invoice_extraction_node_returns_structured_invoice():
    invoice = {
        "supplier_name": "Acme Supplies",
        "invoice_number": "INV-2026-001",
        "currency": "ZAR",
        "line_items": [],
        "subtotal": 0,
        "tax_amount": 0,
        "total_amount": 0,
    }
    node = {
        "id": "invoice-extraction-1",
        "type": "workflow",
        "data": {
            "category": "invoice_extraction",
            "prompt": "Extract carefully.",
        },
    }
    context = NodeExecutionContext(
        text="Invoice INV-2026-001 from Acme Supplies.",
    )

    with patch(
        "app.services.visual_workflow_service.extract_invoice",
        new_callable=AsyncMock,
        return_value=invoice,
    ) as extract_mock:
        result = await execute_node_with_context(node, context)

    extract_mock.assert_awaited_once_with(
        text=context.text,
        data=None,
        custom_prompt="Extract carefully.",
    )
    assert result.data == invoice
    assert result.has_data is True
    assert '"invoice_number": "INV-2026-001"' in result.text


@pytest.mark.asyncio
async def test_invoice_extraction_node_passes_structured_input():
    invoice = {"invoice_number": "INV-2026-002"}
    source_data = {"document_id": "doc-123"}
    node = {
        "id": "invoice-extraction-1",
        "type": "workflow",
        "data": {"category": "invoice_extraction"},
    }
    context = NodeExecutionContext(
        text="Invoice text",
        data=source_data,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.extract_invoice",
        new_callable=AsyncMock,
        return_value=invoice,
    ) as extract_mock:
        result = await execute_node_with_context(node, context)

    assert extract_mock.await_args.kwargs["data"] == source_data
    assert result.data == invoice
    assert result.has_data is True


@pytest.mark.asyncio
async def test_invoice_validation_node_requires_structured_input():
    node = {
        "id": "invoice-validation-1",
        "type": "workflow",
        "data": {"category": "invoice_validation"},
    }
    context = NodeExecutionContext(text="Invoice text")

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured invoice data",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_invoice_validation_node_returns_structured_report():
    invoice = {"invoice_number": "INV-2026-001"}
    report = {
        "status": "valid",
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "checks": {},
        "invoice": invoice,
    }
    node = {
        "id": "invoice-validation-1",
        "type": "workflow",
        "data": {"category": "invoice_validation"},
    }
    context = NodeExecutionContext(
        text="Invoice details",
        data=invoice,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.validate_invoice",
        return_value=report,
    ) as validate_mock:
        result = await execute_node_with_context(node, context)

    validate_mock.assert_called_once_with(invoice)
    assert result.data == report
    assert result.has_data is True
    assert '"status": "valid"' in result.text


@pytest.mark.asyncio
async def test_transaction_categorization_node_returns_structured_results():
    transactions = [
        {
            "transaction_id": "TX-001",
            "description": "Checkers",
            "direction": "debit",
            "amount": "450.00",
        }
    ]
    report = {
        "status": "completed",
        "total_transactions": 1,
        "categorized_count": 1,
        "needs_review_count": 0,
        "human_review_required": False,
        "results": [],
    }
    node = {
        "id": "transaction-categorization-1",
        "type": "workflow",
        "data": {"category": "transaction_categorization"},
    }
    context = NodeExecutionContext(
        text="Bank transactions",
        data={"transactions": transactions},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.categorize_transactions",
        return_value=report,
    ) as categorize_mock:
        result = await execute_node_with_context(node, context)

    categorize_mock.assert_called_once_with(
        transactions,
        categories=None,
    )
    assert result.data == report
    assert result.has_data is True
    assert '"status": "completed"' in result.text


@pytest.mark.asyncio
async def test_transaction_categorization_node_passes_custom_categories():
    transactions = [
        {
            "transaction_id": "TX-002",
            "description": "Monthly software payment",
            "direction": "debit",
            "amount": "199.00",
        }
    ]
    categories = {
        "software": ["software", "licence"],
    }
    report = {
        "status": "completed",
        "total_transactions": 1,
        "categorized_count": 1,
        "needs_review_count": 0,
        "human_review_required": False,
        "results": [],
    }
    node = {
        "id": "transaction-categorization-2",
        "type": "workflow",
        "data": {
            "category": "transaction_categorization",
            "categories": categories,
        },
    }
    context = NodeExecutionContext(
        text="Bank transactions",
        data={"transactions": transactions},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.categorize_transactions",
        return_value=report,
    ) as categorize_mock:
        result = await execute_node_with_context(node, context)

    categorize_mock.assert_called_once_with(
        transactions,
        categories=categories,
    )
    assert result.data == report
    assert result.has_data is True


@pytest.mark.asyncio
async def test_transaction_categorization_node_requires_structured_input():
    node = {
        "id": "transaction-categorization-3",
        "type": "workflow",
        "data": {"category": "transaction_categorization"},
    }
    context = NodeExecutionContext(text="Bank transactions")

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured transaction data",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_transaction_categorization_node_requires_transactions_list():
    node = {
        "id": "transaction-categorization-4",
        "type": "workflow",
        "data": {"category": "transaction_categorization"},
    }
    context = NodeExecutionContext(
        text="Bank transactions",
        data={"records": []},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires a transactions list",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_transaction_categorization_node_wraps_service_errors():
    from app.services.finance_service import TransactionCategorisationError

    transactions = [
        {
            "transaction_id": "TX-003",
            "description": "Checkers",
            "direction": "debit",
            "amount": "450.00",
        }
    ]
    node = {
        "id": "transaction-categorization-5",
        "type": "workflow",
        "data": {"category": "transaction_categorization"},
    }
    context = NodeExecutionContext(
        text="Bank transactions",
        data={"transactions": transactions},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.categorize_transactions",
        side_effect=TransactionCategorisationError("Invalid transaction amount."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Transaction categorisation failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_transaction_categorization_node_rejects_oversized_output():
    transactions = [
        {
            "transaction_id": "TX-004",
            "description": "Checkers",
            "direction": "debit",
            "amount": "450.00",
        }
    ]
    report = {"status": "completed", "details": "x" * 100}
    node = {
        "id": "transaction-categorization-6",
        "type": "workflow",
        "data": {"category": "transaction_categorization"},
    }
    context = NodeExecutionContext(
        text="Bank transactions",
        data={"transactions": transactions},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.categorize_transactions",
        return_value=report,
    ), patch(
        "app.services.visual_workflow_service.MAX_NODE_OUTPUT_LENGTH",
        20,
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="output exceeds the maximum length",
        ):
            await execute_node_with_context(node, context)

@pytest.mark.asyncio
async def test_expense_management_node_returns_structured_results():
    expenses = [
        {
            "expense_id": "EXP-001",
            "merchant": "Office Supplies",
            "expense_date": "2026-12-30",
            "amount": "1250.50",
            "currency": "ZAR",
            "category": "office",
            "payment_method": "card",
            "receipt_reference": "REC-001",
        }
    ]
    report = {
        "status": "completed",
        "total_expenses": 1,
        "submitted_count": 1,
        "needs_review_count": 0,
        "human_review_required": False,
        "totals_by_currency": {"ZAR": "1250.50"},
        "results": [],
    }
    node = {
        "id": "expense-management-1",
        "type": "workflow",
        "data": {"category": "expense_management"},
    }
    context = NodeExecutionContext(
        text="Expenses",
        data={"expenses": expenses},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.manage_expenses",
        return_value=report,
    ) as manage_mock:
        result = await execute_node_with_context(node, context)

    manage_mock.assert_called_once_with(expenses)
    assert result.data == report
    assert result.has_data is True
    assert result.text == __import__("json").dumps(report, ensure_ascii=False)


@pytest.mark.asyncio
async def test_expense_management_node_requires_structured_input():
    node = {
        "id": "expense-management-2",
        "type": "workflow",
        "data": {"category": "expense_management"},
    }
    context = NodeExecutionContext(text="Expenses")

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured expense data",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_expense_management_node_requires_expenses_list():
    node = {
        "id": "expense-management-3",
        "type": "workflow",
        "data": {"category": "expense_management"},
    }
    context = NodeExecutionContext(
        text="Expenses",
        data={"records": []},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires an expenses list",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_expense_management_node_wraps_service_errors():
    node = {
        "id": "expense-management-4",
        "type": "workflow",
        "data": {"category": "expense_management"},
    }
    context = NodeExecutionContext(
        text="Expenses",
        data={"expenses": []},
        has_data=True,
    )
    expense_error = __import__(
        "app.services.finance_service",
        fromlist=["ExpenseManagementError"],
    ).ExpenseManagementError

    with patch(
        "app.services.visual_workflow_service.manage_expenses",
        side_effect=expense_error("Invalid expense amount."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Expense management failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_expense_management_node_rejects_oversized_output():
    expenses = [
        {
            "expense_id": "EXP-002",
            "merchant": "Office Supplies",
            "expense_date": "2026-12-30",
            "amount": "100.00",
            "currency": "ZAR",
            "category": "office",
            "payment_method": "card",
        }
    ]
    node = {
        "id": "expense-management-5",
        "type": "workflow",
        "data": {"category": "expense_management"},
    }
    context = NodeExecutionContext(
        text="Expenses",
        data={"expenses": expenses},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.manage_expenses",
        return_value={"status": "completed", "details": "x" * 100},
    ):
        with patch(
            "app.services.visual_workflow_service.MAX_NODE_OUTPUT_LENGTH",
            20,
        ):
            with pytest.raises(
                WorkflowValidationError,
                match="output exceeds the maximum length",
            ):
                await execute_node_with_context(node, context)

@pytest.mark.asyncio
async def test_invoice_extraction_node_wraps_service_errors():
    from app.services.finance_service import InvoiceExtractionError

    node = {
        "id": "invoice-extraction-1",
        "type": "workflow",
        "data": {"category": "invoice_extraction"},
    }
    context = NodeExecutionContext(text="Invoice text")

    with patch(
        "app.services.visual_workflow_service.extract_invoice",
        new_callable=AsyncMock,
        side_effect=InvoiceExtractionError("Could not parse invoice."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Invoice extraction failed",
        ):
            await execute_node_with_context(node, context)

@pytest.mark.asyncio
async def test_resume_parsing_node_returns_structured_candidate_profile():
    profile = {
        "full_name": "Alex Morgan",
        "email": "alex@example.com",
        "phone": None,
        "location": None,
        "summary": "Software developer",
        "skills": ["Python", "React"],
        "qualifications": [],
        "work_experience": [],
        "certifications": [],
        "languages": [],
    }
    node = {
        "id": "resume-parsing-1",
        "type": "workflow",
        "data": {
            "category": "resume_parsing",
            "prompt": "Extract technical skills.",
        },
    }
    context = NodeExecutionContext(text="Alex Morgan - Python and React developer.")

    with patch(
        "app.services.visual_workflow_service.extract_resume",
        new_callable=AsyncMock,
        return_value=profile,
    ) as extract_mock:
        result = await execute_node_with_context(node, context)

    extract_mock.assert_awaited_once_with(
        text=context.text,
        data=None,
        custom_prompt="Extract technical skills.",
    )
    assert result.data == profile
    assert result.has_data is True
    assert '"full_name": "Alex Morgan"' in result.text


@pytest.mark.asyncio
async def test_resume_parsing_node_passes_structured_input():
    profile = {
        "full_name": "Jamie Lee",
        "email": None,
        "phone": None,
        "location": None,
        "summary": None,
        "skills": [],
        "qualifications": [],
        "work_experience": [],
        "certifications": [],
        "languages": [],
    }
    source_data = {"document_id": "resume-123"}
    node = {
        "id": "resume-parsing-2",
        "type": "workflow",
        "data": {"category": "resume_parsing"},
    }
    context = NodeExecutionContext(
        text="Resume text",
        data=source_data,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.extract_resume",
        new_callable=AsyncMock,
        return_value=profile,
    ) as extract_mock:
        result = await execute_node_with_context(node, context)

    extract_mock.assert_awaited_once_with(
        text=context.text,
        data=source_data,
        custom_prompt="",
    )
    assert result.data == profile
    assert result.has_data is True


@pytest.mark.asyncio
async def test_resume_parsing_node_wraps_service_errors():
    from app.services.human_resources_service import ResumeExtractionError

    node = {
        "id": "resume-parsing-3",
        "type": "workflow",
        "data": {"category": "resume_parsing"},
    }
    context = NodeExecutionContext(text="Resume text")

    with patch(
        "app.services.visual_workflow_service.extract_resume",
        new_callable=AsyncMock,
        side_effect=ResumeExtractionError("Could not parse resume."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Resume parsing failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_resume_parsing_node_rejects_non_text_prompt():
    node = {
        "id": "resume-parsing-4",
        "type": "workflow",
        "data": {
            "category": "resume_parsing",
            "prompt": {"invalid": "prompt"},
        },
    }
    context = NodeExecutionContext(text="Resume text")

    with pytest.raises(
        WorkflowValidationError,
        match="Node prompt must be text",
    ):
        await execute_node_with_context(node, context)
@pytest.mark.asyncio
async def test_candidate_screening_node_passes_structured_input():
    candidate_profile = {
        "full_name": "Alex Morgan",
        "email": None,
        "phone": None,
        "location": None,
        "summary": "Python developer",
        "skills": ["Python", "React"],
        "qualifications": [],
        "work_experience": [],
        "certifications": [],
        "languages": [],
    }
    screening_result = {
        "requirements_assessment": [
            {
                "requirement": "Python experience",
                "status": "supported",
                "evidence": ["Python"],
                "explanation": "Python is listed as a skill.",
            }
        ],
        "overall_status": "human_review_required",
        "recommendation": "Human review is required.",
    }
    node = {
        "id": "candidate-screening-1",
        "type": "workflow",
        "data": {
            "category": "candidate_screening",
            "job_requirements": ["Python experience"],
            "prompt": "Use concise explanations.",
        },
    }
    context = NodeExecutionContext(
        text="Structured candidate profile",
        data=candidate_profile,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.screen_candidate",
        new_callable=AsyncMock,
        return_value=screening_result,
    ) as screening_mock:
        result = await execute_node_with_context(node, context)

    screening_mock.assert_awaited_once_with(
        candidate_profile=candidate_profile,
        job_requirements=["Python experience"],
        custom_prompt="Use concise explanations.",
    )
    assert result.data == screening_result
    assert result.has_data is True
    assert '"overall_status": "human_review_required"' in result.text


@pytest.mark.asyncio
async def test_candidate_screening_node_rejects_missing_structured_input():
    node = {
        "id": "candidate-screening-2",
        "type": "workflow",
        "data": {
            "category": "candidate_screening",
            "job_requirements": ["Python experience"],
        },
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires a structured candidate profile",
    ):
        await execute_node_with_context(
            node,
            NodeExecutionContext(text="Candidate profile text"),
        )


@pytest.mark.asyncio
async def test_candidate_screening_node_rejects_non_text_prompt():
    node = {
        "id": "candidate-screening-3",
        "type": "workflow",
        "data": {
            "category": "candidate_screening",
            "job_requirements": ["Python experience"],
            "prompt": {"invalid": "prompt"},
        },
    }
    context = NodeExecutionContext(
        text="Candidate profile",
        data={"skills": ["Python"]},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="Node prompt must be text",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_candidate_screening_node_wraps_service_errors():
    from app.services.human_resources_service import CandidateScreeningError

    node = {
        "id": "candidate-screening-4",
        "type": "workflow",
        "data": {
            "category": "candidate_screening",
            "job_requirements": ["Python experience"],
        },
    }
    context = NodeExecutionContext(
        text="Candidate profile",
        data={"skills": ["Python"]},
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.screen_candidate",
        new_callable=AsyncMock,
        side_effect=CandidateScreeningError("Invalid candidate profile."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Candidate screening failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_candidate_screening_node_passes_empty_prompt_by_default():
    candidate_profile = {
        "full_name": "Jamie Lee",
        "email": None,
        "phone": None,
        "location": None,
        "summary": None,
        "skills": ["JavaScript"],
        "qualifications": [],
        "work_experience": [],
        "certifications": [],
        "languages": [],
    }
    screening_result = {
        "requirements_assessment": [],
        "overall_status": "human_review_required",
        "recommendation": "Human review is required.",
    }
    node = {
        "id": "candidate-screening-5",
        "type": "workflow",
        "data": {
            "category": "candidate_screening",
            "job_requirements": ["JavaScript experience"],
        },
    }
    context = NodeExecutionContext(
        text="Candidate profile",
        data=candidate_profile,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.screen_candidate",
        new_callable=AsyncMock,
        return_value=screening_result,
    ) as screening_mock:
        result = await execute_node_with_context(node, context)

    screening_mock.assert_awaited_once_with(
        candidate_profile=candidate_profile,
        job_requirements=["JavaScript experience"],
        custom_prompt="",
    )
    assert result.data == screening_result
    assert result.has_data is True

@pytest.mark.asyncio
async def test_interview_evaluation_node_passes_structured_input():
    interview_feedback = {
        "interview_stage": "technical",
        "interviewer_notes": "Candidate explained the solution clearly.",
        "responses": [
            {
                "question": "How do you debug Python applications?",
                "response": "I use logging and a debugger.",
            }
        ],
    }
    evaluation_criteria = [
        "Problem-solving",
        "Technical communication",
    ]
    evaluation_result = {
        "criterion_assessments": [
            {
                "criterion": "Problem-solving",
                "status": "demonstrated",
                "evidence": ["I use logging and a debugger."],
                "explanation": "The response describes a debugging approach.",
            },
            {
                "criterion": "Technical communication",
                "status": "demonstrated",
                "evidence": ["explained the solution clearly"],
                "explanation": "The interviewer notes support this criterion.",
            },
        ],
        "overall_status": "human_review_required",
        "recommendation": "Human review is required.",
    }
    node = {
        "id": "interview-evaluation-1",
        "type": "workflow",
        "data": {
            "category": "interview_evaluation",
            "evaluation_criteria": evaluation_criteria,
            "prompt": "Use concise explanations.",
        },
    }
    context = NodeExecutionContext(
        text="Structured interview feedback",
        data=interview_feedback,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.evaluate_interview",
        new_callable=AsyncMock,
        return_value=evaluation_result,
    ) as evaluation_mock:
        result = await execute_node_with_context(node, context)

    evaluation_mock.assert_awaited_once_with(
        interview_feedback=interview_feedback,
        evaluation_criteria=evaluation_criteria,
        custom_prompt="Use concise explanations.",
    )
    assert result.data == evaluation_result
    assert result.has_data is True
    assert '"overall_status": "human_review_required"' in result.text


@pytest.mark.asyncio
async def test_interview_evaluation_node_rejects_missing_structured_input():
    node = {
        "id": "interview-evaluation-2",
        "type": "workflow",
        "data": {
            "category": "interview_evaluation",
            "evaluation_criteria": ["Problem-solving"],
        },
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured interview feedback",
    ):
        await execute_node_with_context(
            node,
            NodeExecutionContext(text="Interview feedback text"),
        )


@pytest.mark.asyncio
async def test_interview_evaluation_node_rejects_non_text_prompt():
    node = {
        "id": "interview-evaluation-3",
        "type": "workflow",
        "data": {
            "category": "interview_evaluation",
            "evaluation_criteria": ["Problem-solving"],
            "prompt": {"invalid": "prompt"},
        },
    }
    context = NodeExecutionContext(
        text="Interview feedback",
        data={
            "interview_stage": "technical",
            "interviewer_notes": "Good explanation.",
            "responses": [
                {
                    "question": "Explain debugging.",
                    "response": "I use a debugger.",
                }
            ],
        },
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="Node prompt must be text",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_interview_evaluation_node_wraps_service_errors():
    from app.services.human_resources_service import InterviewEvaluationError

    node = {
        "id": "interview-evaluation-4",
        "type": "workflow",
        "data": {
            "category": "interview_evaluation",
            "evaluation_criteria": ["Problem-solving"],
        },
    }
    context = NodeExecutionContext(
        text="Interview feedback",
        data={
            "interview_stage": "technical",
            "interviewer_notes": "Good explanation.",
            "responses": [
                {
                    "question": "Explain debugging.",
                    "response": "I use a debugger.",
                }
            ],
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.evaluate_interview",
        new_callable=AsyncMock,
        side_effect=InterviewEvaluationError("Invalid interview feedback."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Interview evaluation failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_interview_evaluation_node_passes_empty_prompt_by_default():
    interview_feedback = {
        "interview_stage": "technical",
        "interviewer_notes": "Candidate gave a clear explanation.",
        "responses": [
            {
                "question": "How do you test code?",
                "response": "I write automated tests.",
            }
        ],
    }
    evaluation_criteria = ["Testing knowledge"]
    evaluation_result = {
        "criterion_assessments": [
            {
                "criterion": "Testing knowledge",
                "status": "demonstrated",
                "evidence": ["I write automated tests."],
                "explanation": "The response provides relevant evidence.",
            }
        ],
        "overall_status": "human_review_required",
        "recommendation": "Human review is required.",
    }
    node = {
        "id": "interview-evaluation-5",
        "type": "workflow",
        "data": {
            "category": "interview_evaluation",
            "evaluation_criteria": evaluation_criteria,
        },
    }
    context = NodeExecutionContext(
        text="Interview feedback",
        data=interview_feedback,
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.evaluate_interview",
        new_callable=AsyncMock,
        return_value=evaluation_result,
    ) as evaluation_mock:
        result = await execute_node_with_context(node, context)

    evaluation_mock.assert_awaited_once_with(
        interview_feedback=interview_feedback,
        evaluation_criteria=evaluation_criteria,
        custom_prompt="",
    )
    assert result.data == evaluation_result
    assert result.has_data is True
@pytest.mark.asyncio
async def test_employee_onboarding_node_generates_structured_plan():
    employee = {
        "employee_id": "EMP-001",
        "employee_name": "Alex Morgan",
        "role": "Software Developer",
        "start_date": "2027-01-05",
    }
    onboarding_tasks = [
        {
            "task_id": "TASK-001",
            "title": "Prepare workstation",
            "owner": "IT",
            "due_date": "2027-01-05",
            "required": True,
        },
        {
            "task_id": "TASK-002",
            "title": "Complete orientation",
            "owner": "HR",
            "due_date": "2027-01-06",
            "required": True,
        },
    ]
    completed_task_ids = ["TASK-001"]

    onboarding_result = {
        "employee": employee,
        "tasks": [
            {
                **onboarding_tasks[0],
                "status": "completed",
            },
            {
                **onboarding_tasks[1],
                "status": "outstanding",
            },
        ],
        "summary": {
            "total_tasks": 2,
            "completed_tasks": 1,
            "outstanding_tasks": 1,
        },
        "outstanding_task_ids": ["TASK-002"],
        "overall_status": "in_progress",
        "human_review_required": True,
    }

    node = {
        "id": "employee-onboarding-1",
        "type": "workflow",
        "data": {
            "category": "employee_onboarding",
            "onboarding_tasks": onboarding_tasks,
        },
    }

    context = NodeExecutionContext(
        text="Employee onboarding information",
        data={
            "employee": employee,
            "completed_task_ids": completed_task_ids,
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.generate_employee_onboarding_plan",
        return_value=onboarding_result,
    ) as onboarding_mock:
        result = await execute_node_with_context(node, context)

    onboarding_mock.assert_called_once_with(
        employee=employee,
        tasks=onboarding_tasks,
        completed_task_ids=completed_task_ids,
    )

    assert result.data == onboarding_result
    assert result.has_data is True
    assert '"overall_status": "in_progress"' in result.text


@pytest.mark.asyncio
async def test_employee_onboarding_node_rejects_missing_structured_input():
    node = {
        "id": "employee-onboarding-2",
        "type": "workflow",
        "data": {
            "category": "employee_onboarding",
            "onboarding_tasks": [],
        },
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured employee data",
    ):
        await execute_node_with_context(
            node,
            NodeExecutionContext(text="Employee onboarding information"),
        )


@pytest.mark.asyncio
async def test_employee_onboarding_node_rejects_missing_employee_object():
    node = {
        "id": "employee-onboarding-3",
        "type": "workflow",
        "data": {
            "category": "employee_onboarding",
            "onboarding_tasks": [],
        },
    }

    context = NodeExecutionContext(
        text="Employee onboarding information",
        data={
            "completed_task_ids": [],
        },
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires an employee object",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_employee_onboarding_node_wraps_service_errors():
    from app.services.human_resources_service import EmployeeOnboardingError

    employee = {
        "employee_id": "EMP-001",
        "employee_name": "Alex Morgan",
        "role": "Software Developer",
        "start_date": "2027-01-05",
    }

    node = {
        "id": "employee-onboarding-4",
        "type": "workflow",
        "data": {
            "category": "employee_onboarding",
            "onboarding_tasks": [],
        },
    }

    context = NodeExecutionContext(
        text="Employee onboarding information",
        data={
            "employee": employee,
            "completed_task_ids": [],
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.generate_employee_onboarding_plan",
        side_effect=EmployeeOnboardingError("Invalid onboarding tasks."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Employee onboarding failed",
        ):
            await execute_node_with_context(node, context)

@pytest.mark.asyncio
async def test_bank_reconciliation_node_returns_structured_results():
    bank_transactions = [
        {
            "bank_transaction_id": "BANK-001",
            "reference": "INV-1001",
            "transaction_date": "2026-12-29",
            "amount": "1500.00",
            "currency": "ZAR",
            "direction": "debit",
        }
    ]
    recorded_transactions = [
        {
            "recorded_transaction_id": "LEDGER-001",
            "reference": "INV-1001",
            "transaction_date": "2026-12-29",
            "amount": "1500.00",
            "currency": "ZAR",
            "direction": "debit",
        }
    ]
    report = {
        "matched_count": 1,
        "bank_unmatched_count": 0,
        "ledger_unmatched_count": 0,
        "needs_review_count": 0,
        "human_review_required": False,
    }
    node = {
        "id": "bank-reconciliation-1",
        "type": "workflow",
        "data": {"category": "bank_reconciliation"},
    }
    context = NodeExecutionContext(
        text="Bank reconciliation",
        data={
            "bank_transactions": bank_transactions,
            "recorded_transactions": recorded_transactions,
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.reconcile_bank_transactions",
        return_value=report,
    ) as reconcile_mock:
        result = await execute_node_with_context(node, context)

    reconcile_mock.assert_called_once_with(
        bank_transactions=bank_transactions,
        recorded_transactions=recorded_transactions,
    )
    assert result.data == report
    assert result.has_data is True
    assert '"matched_count": 1' in result.text


@pytest.mark.asyncio
async def test_bank_reconciliation_node_requires_structured_input():
    node = {
        "id": "bank-reconciliation-2",
        "type": "workflow",
        "data": {"category": "bank_reconciliation"},
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured transaction data",
    ):
        await execute_node_with_context(
            node,
            NodeExecutionContext(text="Bank reconciliation"),
        )


@pytest.mark.asyncio
async def test_bank_reconciliation_node_requires_bank_transactions_list():
    node = {
        "id": "bank-reconciliation-3",
        "type": "workflow",
        "data": {"category": "bank_reconciliation"},
    }
    context = NodeExecutionContext(
        text="Bank reconciliation",
        data={"recorded_transactions": []},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires a bank_transactions list",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_bank_reconciliation_node_requires_recorded_transactions_list():
    node = {
        "id": "bank-reconciliation-4",
        "type": "workflow",
        "data": {"category": "bank_reconciliation"},
    }
    context = NodeExecutionContext(
        text="Bank reconciliation",
        data={"bank_transactions": []},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires a recorded_transactions list",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_bank_reconciliation_node_wraps_service_errors():
    from app.services.finance_service import BankReconciliationError

    node = {
        "id": "bank-reconciliation-5",
        "type": "workflow",
        "data": {"category": "bank_reconciliation"},
    }
    context = NodeExecutionContext(
        text="Bank reconciliation",
        data={
            "bank_transactions": [],
            "recorded_transactions": [],
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.reconcile_bank_transactions",
        side_effect=BankReconciliationError("Invalid transaction record."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Bank reconciliation failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_bank_reconciliation_node_rejects_oversized_output():
    node = {
        "id": "bank-reconciliation-6",
        "type": "workflow",
        "data": {"category": "bank_reconciliation"},
    }
    context = NodeExecutionContext(
        text="Bank reconciliation",
        data={
            "bank_transactions": [],
            "recorded_transactions": [],
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.reconcile_bank_transactions",
        return_value={"details": "x" * 100000},
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="output exceeds the maximum length",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_financial_reporting_node_returns_structured_results():
    transactions = [
        {
            "transaction_id": "TX-001",
            "transaction_date": "2026-12-15",
            "amount": "1500.00",
            "currency": "ZAR",
            "direction": "credit",
            "category": "Sales",
        }
    ]
    report = {
        "report_type": "operational_summary",
        "period_start": "2026-12-01",
        "period_end": "2026-12-31",
        "audited": False,
        "currency_summaries": [],
        "human_review_required": False,
    }
    node = {
        "id": "financial-reporting-1",
        "type": "workflow",
        "data": {"category": "financial_reporting"},
    }
    context = NodeExecutionContext(
        text="Financial reporting",
        data={
            "transactions": transactions,
            "period_start": "2026-12-01",
            "period_end": "2026-12-31",
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.generate_financial_report",
        return_value=report,
    ) as report_mock:
        result = await execute_node_with_context(node, context)

    report_mock.assert_called_once_with(
        transactions=transactions,
        period_start="2026-12-01",
        period_end="2026-12-31",
    )
    assert result.data == report
    assert result.has_data is True
    assert '"report_type": "operational_summary"' in result.text


@pytest.mark.asyncio
async def test_financial_reporting_node_requires_structured_input():
    node = {
        "id": "financial-reporting-2",
        "type": "workflow",
        "data": {"category": "financial_reporting"},
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured transaction data",
    ):
        await execute_node_with_context(
            node,
            NodeExecutionContext(text="Financial reporting"),
        )


@pytest.mark.asyncio
async def test_financial_reporting_node_requires_transactions_list():
    node = {
        "id": "financial-reporting-3",
        "type": "workflow",
        "data": {"category": "financial_reporting"},
    }
    context = NodeExecutionContext(
        text="Financial reporting",
        data={
            "period_start": "2026-12-01",
            "period_end": "2026-12-31",
        },
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires a transactions list",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_financial_reporting_node_requires_period_date_strings():
    node = {
        "id": "financial-reporting-4",
        "type": "workflow",
        "data": {
            "category": "financial_reporting",
        },
    }
    context = NodeExecutionContext(
        text="Financial reporting",
        data={
            "transactions": [],
            "period_start": "2026-12-01",
        },
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires period_start and period_end strings",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_financial_reporting_node_wraps_service_errors():
    from app.services.finance_service import FinancialReportingError

    node = {
        "id": "financial-reporting-5",
        "type": "workflow",
        "data": {"category": "financial_reporting"},
    }
    context = NodeExecutionContext(
        text="Financial reporting",
        data={
            "transactions": [],
            "period_start": "2026-12-01",
            "period_end": "2026-12-31",
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.generate_financial_report",
        side_effect=FinancialReportingError("Invalid reporting period."),
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="Financial reporting failed",
        ):
            await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_financial_reporting_node_rejects_oversized_output():
    node = {
        "id": "financial-reporting-6",
        "type": "workflow",
        "data": {"category": "financial_reporting"},
    }
    context = NodeExecutionContext(
        text="Financial reporting",
        data={
            "transactions": [],
            "period_start": "2026-12-01",
            "period_end": "2026-12-31",
        },
        has_data=True,
    )

    with patch(
        "app.services.visual_workflow_service.generate_financial_report",
        return_value={"details": "x" * 100000},
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="output exceeds the maximum length",
        ):
            await execute_node_with_context(node, context)

@pytest.mark.asyncio
async def test_payment_approval_node_returns_pending_request():
    node = {
        "id": "payment-approval-1",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }
    payment = {
        "payment_reference": "PAY-001",
        "payee": "Example Supplier",
        "amount": "1500.00",
        "currency": "ZAR",
        "description": "Invoice INV-001",
    }
    context = NodeExecutionContext(
        text="Payment approval",
        data={"payment": payment},
        has_data=True,
    )

    result = await execute_node_with_context(node, context)

    assert result.has_data is True
    assert result.data["status"] == "pending"
    assert result.data["decision"] is None
    assert result.data["payment"] == payment
    assert result.data["requires_human_approval"] is True
    assert result.data["payment_executed"] is False


@pytest.mark.asyncio
async def test_payment_approval_node_requires_structured_input():
    node = {
        "id": "payment-approval-2",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }

    with pytest.raises(
        WorkflowValidationError,
        match="requires structured payment data",
    ):
        await execute_node_with_context(
            node,
            NodeExecutionContext(text="Payment approval"),
        )


@pytest.mark.asyncio
async def test_payment_approval_node_requires_payment_object():
    node = {
        "id": "payment-approval-3",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }
    context = NodeExecutionContext(
        text="Payment approval",
        data={"amount": "1500.00"},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="requires a payment object",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    [
        "payment_reference",
        "payee",
        "description",
    ],
)
async def test_payment_approval_node_requires_valid_text_fields(field):
    node = {
        "id": "payment-approval-4",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }
    payment = {
        "payment_reference": "PAY-001",
        "payee": "Example Supplier",
        "amount": "1500.00",
        "currency": "ZAR",
        "description": "Invoice INV-001",
    }
    payment[field] = "   "

    context = NodeExecutionContext(
        text="Payment approval",
        data={"payment": payment},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match=f"requires a valid {field}",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "amount",
    [
        "",
        "invalid",
        "NaN",
        "Infinity",
        "0",
        "-10.00",
        "1000000000000001",
    ],
)
async def test_payment_approval_node_rejects_invalid_amounts(amount):
    node = {
        "id": "payment-approval-5",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }
    payment = {
        "payment_reference": "PAY-001",
        "payee": "Example Supplier",
        "amount": amount,
        "currency": "ZAR",
        "description": "Invoice INV-001",
    }
    context = NodeExecutionContext(
        text="Payment approval",
        data={"payment": payment},
        has_data=True,
    )

    with pytest.raises(WorkflowValidationError):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
@pytest.mark.parametrize("currency", ["zar", "US", "USDD", "", None, 123])
async def test_payment_approval_node_rejects_invalid_currency(currency):
    node = {
        "id": "payment-approval-6",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }
    payment = {
        "payment_reference": "PAY-001",
        "payee": "Example Supplier",
        "amount": "1500.00",
        "currency": currency,
        "description": "Invoice INV-001",
    }
    context = NodeExecutionContext(
        text="Payment approval",
        data={"payment": payment},
        has_data=True,
    )

    with pytest.raises(
        WorkflowValidationError,
        match="three-letter uppercase currency code",
    ):
        await execute_node_with_context(node, context)


@pytest.mark.asyncio
async def test_payment_approval_node_rejects_oversized_output():
    node = {
        "id": "payment-approval-7",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    }
    payment = {
        "payment_reference": "P" * 200,
        "payee": "S" * 200,
        "amount": "1500.00",
        "currency": "ZAR",
        "description": "D" * 200,
    }
    context = NodeExecutionContext(
        text="Payment approval",
        data={"payment": payment},
        has_data=True,
    )

    from app.services import visual_workflow_service

    with patch.object(
        visual_workflow_service,
        "MAX_NODE_OUTPUT_LENGTH",
        50,
    ):
        with pytest.raises(
            WorkflowValidationError,
            match="output exceeds the maximum length",
        ):
            await execute_node_with_context(node, context)

def test_payment_approval_must_connect_directly_to_output():
    nodes = make_nodes()
    nodes[1]["data"]["category"] = "payment_approval"

    validate_workflow(nodes, make_edges())


def test_payment_approval_rejects_downstream_processing_node():
    nodes = make_nodes()
    nodes[1]["data"]["category"] = "payment_approval"

    nodes.append({
        "id": "debugging-1",
        "type": "workflow",
        "data": {"category": "debugging"},
    })

    edges = [
        {"id": "e1", "source": "start-1", "target": "coding-1"},
        {"id": "e2", "source": "coding-1", "target": "debugging-1"},
        {"id": "e3", "source": "debugging-1", "target": "output-1"},
    ]

    with pytest.raises(
        WorkflowValidationError,
        match="Payment Approval nodes may only connect to the Output node",
    ):
        validate_workflow(nodes, edges)


def test_workflow_rejects_multiple_payment_approval_nodes():
    nodes = make_nodes()
    nodes[1]["data"]["category"] = "payment_approval"

    nodes.append({
        "id": "payment-approval-2",
        "type": "workflow",
        "data": {"category": "payment_approval"},
    })

    with pytest.raises(
        WorkflowValidationError,
        match="at most one Payment Approval node",
    ):
        validate_workflow(nodes, make_edges())
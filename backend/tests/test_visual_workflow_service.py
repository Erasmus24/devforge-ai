
import pytest

from unittest.mock import AsyncMock, patch

from app.services.visual_workflow_service import (
    WorkflowValidationError,
    validate_workflow,
    get_execution_order,
    execute_node,
)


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

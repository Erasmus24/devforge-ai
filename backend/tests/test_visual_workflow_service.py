
import pytest

from unittest.mock import AsyncMock, patch

from app.services.visual_workflow_service import (
    WorkflowValidationError,
    validate_workflow,
    get_execution_order,
    execute_node,
    execute_visual_workflow,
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

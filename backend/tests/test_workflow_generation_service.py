import json

import pytest

from app.services import workflow_generation_service as service
from app.services.visual_workflow_service import WorkflowValidationError


def valid_workflow():
    return {
        "name": "Customer Support Workflow",
        "nodes": [
            {"id": "start", "category": "trigger"},
            {
                "id": "assistant",
                "category": "gemini",
                "prompt": "Analyse the customer's support request.",
            },
            {"id": "finish", "category": "output"},
        ],
        "edges": [
            {"source": "start", "target": "assistant"},
            {"source": "assistant", "target": "finish"},
        ],
    }


def mock_gemini(monkeypatch, response):
    async def fake_generate_ai_response(**kwargs):
        return response

    monkeypatch.setattr(service, "generate_ai_response", fake_generate_ai_response)


@pytest.mark.asyncio
async def test_generates_valid_workflow_with_visual_defaults(monkeypatch):
    mock_gemini(monkeypatch, json.dumps(valid_workflow()))

    result = await service.generate_workflow_from_description(
        "Create a customer support workflow."
    )

    assert result["name"] == "Customer Support Workflow"
    assert len(result["nodes"]) == 3
    assert len(result["edges"]) == 2

    categories = [node["data"]["category"] for node in result["nodes"]]
    assert categories == ["trigger", "gemini", "output"]

    assert result["nodes"][0]["data"]["label"] == "Start"
    assert result["nodes"][1]["data"]["label"] == "Gemini AI"
    assert result["nodes"][1]["data"]["prompt"] == (
        "Analyse the customer's support request."
    )

    node_ids = {node["id"] for node in result["nodes"]}
    assert all(edge["source"] in node_ids for edge in result["edges"])
    assert all(edge["target"] in node_ids for edge in result["edges"])


@pytest.mark.asyncio
async def test_accepts_markdown_fenced_json(monkeypatch):
    response = "```json\n" + json.dumps(valid_workflow()) + "\n```"
    mock_gemini(monkeypatch, response)

    result = await service.generate_workflow_from_description(
        "Create a customer support workflow."
    )

    assert result["name"] == "Customer Support Workflow"


@pytest.mark.asyncio
async def test_rejects_invalid_json(monkeypatch):
    mock_gemini(monkeypatch, "{invalid json")

    with pytest.raises(WorkflowValidationError, match="invalid JSON"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_empty_model_response(monkeypatch):
    mock_gemini(monkeypatch, "   ")

    with pytest.raises(WorkflowValidationError, match="empty workflow"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_unsupported_node_category(monkeypatch):
    workflow = valid_workflow()
    workflow["nodes"][1]["category"] = "database"

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="unsupported node category"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_non_string_node_category(monkeypatch):
    workflow = valid_workflow()
    workflow["nodes"][1]["category"] = []

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="unsupported node category"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_duplicate_node_ids(monkeypatch):
    workflow = valid_workflow()
    workflow["nodes"][1]["id"] = "start"

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="duplicate node ID"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_unknown_connection_reference(monkeypatch):
    workflow = valid_workflow()
    workflow["edges"][0]["target"] = "missing"

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="unknown node"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_non_string_connection_reference(monkeypatch):
    workflow = valid_workflow()
    workflow["edges"][0]["source"] = []

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="unknown node"):
        await service.generate_workflow_from_description(
            "Create a customer support workflow."
        )


@pytest.mark.asyncio
async def test_rejects_invalid_condition_handle(monkeypatch):
    workflow = {
        "name": "Conditional Workflow",
        "nodes": [
            {"id": "start", "category": "trigger"},
            {
                "id": "condition",
                "category": "condition",
                "condition_value": "approved",
            },
            {"id": "finish", "category": "output"},
        ],
        "edges": [
            {"source": "start", "target": "condition"},
            {
                "source": "condition",
                "target": "finish",
                "sourceHandle": "maybe",
            },
        ],
    }

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="true or false handle"):
        await service.generate_workflow_from_description(
            "Create an approval workflow."
        )


@pytest.mark.asyncio
async def test_rejects_condition_without_condition_value(monkeypatch):
    workflow = {
        "name": "Conditional Workflow",
        "nodes": [
            {"id": "start", "category": "trigger"},
            {"id": "condition", "category": "condition"},
            {"id": "finish", "category": "output"},
        ],
        "edges": [
            {"source": "start", "target": "condition"},
            {
                "source": "condition",
                "target": "finish",
                "sourceHandle": "true",
            },
        ],
    }

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="requires a condition value"):
        await service.generate_workflow_from_description(
            "Create an approval workflow."
        )


@pytest.mark.asyncio
async def test_rejects_circular_workflow(monkeypatch):
    workflow = {
        "name": "Circular Workflow",
        "nodes": [
            {"id": "start", "category": "trigger"},
            {"id": "step", "category": "gemini"},
            {"id": "finish", "category": "output"},
        ],
        "edges": [
            {"source": "start", "target": "step"},
            {"source": "step", "target": "finish"},
            {"source": "step", "target": "start"},
        ],
    }

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError):
        await service.generate_workflow_from_description(
            "Create a workflow."
        )


@pytest.mark.asyncio
async def test_rejects_more_than_maximum_generated_nodes(monkeypatch):
    workflow = valid_workflow()
    workflow["nodes"] = [
        {"id": f"node-{index}", "category": "gemini"}
        for index in range(21)
    ]

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="between 2 and 20 nodes"):
        await service.generate_workflow_from_description(
            "Create a workflow."
        )


@pytest.mark.asyncio
async def test_rejects_more_than_maximum_generated_edges(monkeypatch):
    workflow = valid_workflow()
    workflow["edges"] = [
        {"source": "start", "target": "assistant"}
        for _ in range(41)
    ]

    mock_gemini(monkeypatch, json.dumps(workflow))

    with pytest.raises(WorkflowValidationError, match="more than 40 connections"):
        await service.generate_workflow_from_description(
            "Create a workflow."
        )


@pytest.mark.asyncio
async def test_rejects_blank_description():
    with pytest.raises(WorkflowValidationError, match="description is required"):
        await service.generate_workflow_from_description("   ")


def test_parse_model_json_rejects_non_object_response():
    with pytest.raises(WorkflowValidationError, match="JSON object"):
        service._parse_model_json(json.dumps(["not", "an", "object"]))

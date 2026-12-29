import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api import workflows as workflows_api


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def mock_execution_result():
    return {
        "execution_id": "run-1",
        "workflow_id": "workflow-1",
        "status": "completed",
        "output": "Workflow completed.",
        "output_data": None,
        "has_output_data": False,
        "node_results": [],
    }


def test_execute_workflow_preserves_legacy_text_input(client, monkeypatch):
    received = {}

    async def mock_execute_visual_workflow(**kwargs):
        received.update(kwargs)
        return mock_execution_result()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"input": "Process this customer."},
    )

    assert response.status_code == 200
    assert received == {
        "workflow_id": "workflow-1",
        "input_text": "Process this customer.",
    }


def test_execute_workflow_forwards_structured_object(client, monkeypatch):
    received = {}

    async def mock_execute_visual_workflow(**kwargs):
        received.update(kwargs)
        return mock_execution_result()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )

    structured_data = {
        "customer": {"id": 42, "name": "Ada"},
        "active": True,
        "tags": ["priority", "new"],
    }

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"data": structured_data},
    )

    assert response.status_code == 200
    assert received == {
        "workflow_id": "workflow-1",
        "input_text": None,
        "input_data": structured_data,
    }


def test_execute_workflow_preserves_explicit_json_null(client, monkeypatch):
    received = {}

    async def mock_execute_visual_workflow(**kwargs):
        received.update(kwargs)
        return {
            **mock_execution_result(),
            "output_data": None,
            "has_output_data": True,
        }

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"data": None},
    )

    assert response.status_code == 200
    assert received == {
        "workflow_id": "workflow-1",
        "input_text": None,
        "input_data": None,
    }
    assert response.json()["has_output_data"] is True


def test_execute_workflow_rejects_missing_input_and_data(client):
    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={},
    )

    assert response.status_code == 422


def test_generate_workflow_returns_proposal_without_saving(client, monkeypatch):
    received = {}

    generated_proposal = {
        "name": "Customer Support Workflow",
        "nodes": [
            {
                "id": "node-start",
                "type": "workflow",
                "position": {"x": 100, "y": 100},
                "data": {"category": "trigger", "label": "Start"},
            },
            {
                "id": "node-output",
                "type": "workflow",
                "position": {"x": 400, "y": 100},
                "data": {"category": "output", "label": "Output"},
            },
        ],
        "edges": [
            {
                "id": "edge-start-output",
                "source": "node-start",
                "target": "node-output",
            }
        ],
    }

    async def mock_generate_workflow_from_description(description):
        received["description"] = description
        return generated_proposal

    def unexpected_save(*args, **kwargs):
        raise AssertionError("Generation must not save the workflow.")

    monkeypatch.setattr(
        workflows_api,
        "generate_workflow_from_description",
        mock_generate_workflow_from_description,
    )
    monkeypatch.setattr(
        workflows_api,
        "create_visual_workflow",
        unexpected_save,
    )

    response = client.post(
        "/api/ai/workflows/generate",
        json={
            "description": (
                "Create a customer support workflow that starts "
                "and returns an output."
            )
        },
    )

    assert response.status_code == 200
    assert received["description"].startswith("Create a customer support")
    assert response.json() == generated_proposal


def test_generate_workflow_returns_400_for_invalid_generated_workflow(
    client,
    monkeypatch,
):
    async def mock_generate_workflow_from_description(description):
        raise workflows_api.WorkflowValidationError(
            "A workflow must contain exactly one Output node."
        )

    monkeypatch.setattr(
        workflows_api,
        "generate_workflow_from_description",
        mock_generate_workflow_from_description,
    )

    response = client.post(
        "/api/ai/workflows/generate",
        json={"description": "Create a customer support workflow."},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "A workflow must contain exactly one Output node."
    )


def test_generate_workflow_returns_502_when_generation_service_fails(
    client,
    monkeypatch,
):
    async def mock_generate_workflow_from_description(description):
        raise RuntimeError("Upstream model service unavailable.")

    monkeypatch.setattr(
        workflows_api,
        "generate_workflow_from_description",
        mock_generate_workflow_from_description,
    )

    response = client.post(
        "/api/ai/workflows/generate",
        json={"description": "Create a customer support workflow."},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Workflow generation failed. Please try again."
    )


@pytest.mark.parametrize(
    "description",
    ["", "   ", "short"],
)
def test_generate_workflow_rejects_invalid_description(
    client,
    description,
):
    response = client.post(
        "/api/ai/workflows/generate",
        json={"description": description},
    )

    assert response.status_code == 422

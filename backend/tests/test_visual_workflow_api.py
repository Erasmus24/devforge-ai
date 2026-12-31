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


def test_generate_workflow_forwards_selected_domain(client, monkeypatch):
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

    async def mock_generate_workflow_from_description(
        description,
        domain=None,
    ):
        received["description"] = description
        received["domain"] = domain
        return generated_proposal

    monkeypatch.setattr(
        workflows_api,
        "generate_workflow_from_description",
        mock_generate_workflow_from_description,
    )

    response = client.post(
        "/api/ai/workflows/generate",
        json={
            "description": "Create a customer support workflow.",
            "domain": "customer_support",
        },
    )

    assert response.status_code == 200
    assert received == {
        "description": "Create a customer support workflow.",
        "domain": "customer_support",
    }


@pytest.mark.parametrize(
    "domain",
    [
        "unknown_domain",
        "customer_service",
        "Customer_Support",
    ],
)
def test_generate_workflow_rejects_unsupported_domain(client, domain):
    response = client.post(
        "/api/ai/workflows/generate",
        json={
            "description": "Create a customer support workflow.",
            "domain": domain,
        },
    )

    assert response.status_code == 422
def payment_approval_node_result(
    status="completed",
    output_data=None,
    has_output_data=True,
):
    if output_data is None:
        output_data = {
            "status": "pending",
            "decision": None,
            "payment": {
                "payment_reference": "PAY-001",
                "payee": "Example Supplier",
                "amount": "1500.00",
                "currency": "ZAR",
                "description": "Invoice INV-001",
            },
            "requires_human_approval": True,
            "payment_executed": False,
        }

    return {
        "node_id": "approval-1",
        "node_type": "payment_approval",
        "status": status,
        "output": "",
        "output_data": output_data,
        "has_output_data": has_output_data,
        "duration_seconds": 0.01,
        "error": None,
    }


def mock_payment_approval_request():
    return {
        "request_id": "approval-request-1",
        "execution_id": "run-1",
        "payment_details": {
            "payment_reference": "PAY-001",
            "payee": "Example Supplier",
            "amount": "1500.00",
            "currency": "ZAR",
            "description": "Invoice INV-001",
        },
        "status": "pending",
        "created_at": "2026-12-30T18:00:00+00:00",
        "updated_at": "2026-12-30T18:00:00+00:00",
    }


def test_execute_workflow_creates_payment_approval_request(
    client,
    monkeypatch,
):
    execution_result = mock_execution_result()
    execution_result["node_results"] = [
        payment_approval_node_result(),
    ]

    async def mock_execute_visual_workflow(**kwargs):
        return execution_result

    calls = []

    def mock_create_request(execution_id, payment_details):
        calls.append((execution_id, payment_details))
        return mock_payment_approval_request()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )
    monkeypatch.setattr(
        workflows_api,
        "create_payment_approval_request",
        mock_create_request,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"data": {"payment": {"reference": "PAY-001"}}},
    )

    assert response.status_code == 200
    body = response.json()

    assert len(body["approval_requests"]) == 1
    assert body["approval_requests"][0]["request_id"] == "approval-request-1"
    assert body["approval_requests"][0]["status"] == "pending"
    assert calls == [
        (
            "run-1",
            payment_approval_node_result()["output_data"]["payment"],
        )
    ]


def test_execute_workflow_does_not_create_approval_for_failed_execution(
    client,
    monkeypatch,
):
    execution_result = mock_execution_result()
    execution_result["status"] = "failed"
    execution_result["node_results"] = [
        payment_approval_node_result(),
    ]

    async def mock_execute_visual_workflow(**kwargs):
        return execution_result

    calls = []

    def mock_create_request(**kwargs):
        calls.append(kwargs)
        return mock_payment_approval_request()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )
    monkeypatch.setattr(
        workflows_api,
        "create_payment_approval_request",
        mock_create_request,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"input": "Execute workflow."},
    )

    assert response.status_code == 200
    assert response.json()["approval_requests"] == []
    assert calls == []


def test_execute_workflow_does_not_create_approval_for_skipped_node(
    client,
    monkeypatch,
):
    execution_result = mock_execution_result()
    execution_result["node_results"] = [
        payment_approval_node_result(status="skipped"),
    ]

    async def mock_execute_visual_workflow(**kwargs):
        return execution_result

    calls = []

    def mock_create_request(**kwargs):
        calls.append(kwargs)
        return mock_payment_approval_request()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )
    monkeypatch.setattr(
        workflows_api,
        "create_payment_approval_request",
        mock_create_request,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"input": "Execute workflow."},
    )

    assert response.status_code == 200
    assert response.json()["approval_requests"] == []
    assert calls == []


def test_execute_workflow_without_payment_approval_returns_empty_list(
    client,
    monkeypatch,
):
    async def mock_execute_visual_workflow(**kwargs):
        return mock_execution_result()

    calls = []

    def mock_create_request(**kwargs):
        calls.append(kwargs)
        return mock_payment_approval_request()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )
    monkeypatch.setattr(
        workflows_api,
        "create_payment_approval_request",
        mock_create_request,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"input": "Execute workflow."},
    )

    assert response.status_code == 200
    assert response.json()["approval_requests"] == []
    assert calls == []



def test_list_payment_approval_requests(client, monkeypatch):
    approval_request = mock_payment_approval_request()

    monkeypatch.setattr(
        workflows_api,
        "list_payment_approval_requests",
        lambda status=None: [approval_request],
    )

    response = client.get("/api/ai/workflows/payment-approvals")

    assert response.status_code == 200
    assert response.json()["total_requests"] == 1
    assert response.json()["approval_requests"][0]["request_id"] == (
        "approval-request-1"
    )


def test_list_payment_approval_requests_filters_by_status(
    client,
    monkeypatch,
):
    received = {}

    def mock_list_requests(status=None):
        received["status"] = status
        return []

    monkeypatch.setattr(
        workflows_api,
        "list_payment_approval_requests",
        mock_list_requests,
    )

    response = client.get(
        "/api/ai/workflows/payment-approvals?status=pending"
    )

    assert response.status_code == 200
    assert response.json() == {
        "approval_requests": [],
        "total_requests": 0,
    }
    assert received["status"] == "pending"


def test_list_payment_approval_requests_rejects_invalid_status(client):
    response = client.get(
        "/api/ai/workflows/payment-approvals?status=unknown"
    )

    assert response.status_code == 422


def test_get_payment_approval_returns_request_and_decisions(
    client,
    monkeypatch,
):
    approval_request = mock_payment_approval_request()
    decisions = [
        {
            "decision_id": "decision-1",
            "request_id": "approval-request-1",
            "decision": "approved",
            "reviewer_label": "Finance Reviewer",
            "reviewer_identity_verified": False,
            "reason": "Invoice and supporting documents checked.",
            "decided_at": "2026-12-30T18:30:00+00:00",
        }
    ]

    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_request",
        lambda request_id: approval_request,
    )
    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_decisions",
        lambda request_id: decisions,
    )

    response = client.get(
        "/api/ai/workflows/payment-approvals/approval-request-1"
    )

    assert response.status_code == 200
    body = response.json()

    assert body["request"]["status"] == "pending"
    assert body["decisions"][0]["decision"] == "approved"
    assert body["decisions"][0]["reviewer_identity_verified"] is False


def test_get_payment_approval_returns_404_for_missing_request(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_request",
        lambda request_id: None,
    )

    response = client.get(
        "/api/ai/workflows/payment-approvals/missing-request"
    )

    assert response.status_code == 404


@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_decide_payment_approval_records_explicit_decision(
    client,
    monkeypatch,
    decision,
):
    pending_request = mock_payment_approval_request()
    updated_request = {
        **pending_request,
        "status": decision,
    }

    recorded = {}
    payment_execution_calls = []

    decision_history = [
        {
            "decision_id": "decision-1",
            "request_id": "approval-request-1",
            "decision": decision,
            "reviewer_label": "Finance Reviewer",
            "reviewer_identity_verified": False,
            "reason": "Reviewed supporting invoice.",
            "decided_at": "2026-12-30T18:30:00+00:00",
        }
    ]

    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_request",
        lambda request_id: pending_request,
    )

    def mock_record_decision(
        request_id,
        decision,
        reviewer_label,
        reason,
    ):
        recorded.update(
            {
                "request_id": request_id,
                "decision": decision,
                "reviewer_label": reviewer_label,
                "reason": reason,
            }
        )
        return updated_request

    monkeypatch.setattr(
        workflows_api,
        "record_payment_approval_decision",
        mock_record_decision,
    )
    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_decisions",
        lambda request_id: decision_history,
    )

    response = client.post(
        "/api/ai/workflows/payment-approvals/"
        "approval-request-1/decision",
        json={
            "decision": decision,
            "reviewer_label": "Finance Reviewer",
            "reason": "Reviewed supporting invoice.",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["request"]["status"] == decision
    assert body["decisions"][0]["decision"] == decision
    assert body["decisions"][0]["reviewer_identity_verified"] is False

    assert recorded == {
        "request_id": "approval-request-1",
        "decision": decision,
        "reviewer_label": "Finance Reviewer",
        "reason": "Reviewed supporting invoice.",
    }

    assert payment_execution_calls == []


def test_decide_payment_approval_returns_404_for_missing_request(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_request",
        lambda request_id: None,
    )

    response = client.post(
        "/api/ai/workflows/payment-approvals/"
        "missing-request/decision",
        json={
            "decision": "approved",
            "reviewer_label": "Finance Reviewer",
            "reason": "Reviewed invoice.",
        },
    )

    assert response.status_code == 404


def test_decide_payment_approval_rejects_already_decided_request(
    client,
    monkeypatch,
):
    already_approved = {
        **mock_payment_approval_request(),
        "status": "approved",
    }

    calls = []

    monkeypatch.setattr(
        workflows_api,
        "get_payment_approval_request",
        lambda request_id: already_approved,
    )
    monkeypatch.setattr(
        workflows_api,
        "record_payment_approval_decision",
        lambda **kwargs: calls.append(kwargs),
    )

    response = client.post(
        "/api/ai/workflows/payment-approvals/"
        "approval-request-1/decision",
        json={
            "decision": "rejected",
            "reviewer_label": "Finance Reviewer",
            "reason": "Attempted second decision.",
        },
    )

    assert response.status_code == 409
    assert calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {
            "decision": "pending",
            "reviewer_label": "Finance Reviewer",
            "reason": "Reviewed invoice.",
        },
        {
            "decision": "approved",
            "reviewer_label": "   ",
            "reason": "Reviewed invoice.",
        },
        {
            "decision": "approved",
            "reviewer_label": "Finance Reviewer",
            "reason": "   ",
        },
        {
            "decision": "approved",
            "reviewer_label": "Finance Reviewer",
            "reason": "",
        },
    ],
)
def test_decide_payment_approval_rejects_invalid_payload(
    client,
    payload,
):
    response = client.post(
        "/api/ai/workflows/payment-approvals/"
        "approval-request-1/decision",
        json=payload,
    )

    assert response.status_code == 422

def test_execute_workflow_rejects_malformed_payment_approval_output(
    client,
    monkeypatch,
):
    execution_result = mock_execution_result()
    execution_result["node_results"] = [
        payment_approval_node_result(
            output_data={"status": "pending", "payment": None},
        ),
    ]

    async def mock_execute_visual_workflow(**kwargs):
        return execution_result

    calls = []

    def mock_create_request(**kwargs):
        calls.append(kwargs)
        return mock_payment_approval_request()

    monkeypatch.setattr(
        workflows_api,
        "execute_visual_workflow",
        mock_execute_visual_workflow,
    )
    monkeypatch.setattr(
        workflows_api,
        "create_payment_approval_request",
        mock_create_request,
    )

    response = client.post(
        "/api/ai/workflows/workflow-1/execute",
        json={"input": "Execute workflow."},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Workflow execution could not be completed."
    )
    assert calls == []

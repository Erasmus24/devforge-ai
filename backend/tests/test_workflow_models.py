import pytest
from pydantic import ValidationError

from app.models.workflow import (
    WorkflowExecuteRequest,
    WorkflowNodeExecutionResult,
    WorkflowExecuteResponse,
)


def test_workflow_request_accepts_legacy_text_input():
    request = WorkflowExecuteRequest(input="Build an API")

    assert request.input == "Build an API"
    assert request.data is None


@pytest.mark.parametrize(
    "data",
    [
        {"customer": {"name": "Alex"}, "priority": 2},
        [{"id": 1}, {"id": 2}],
        "Process this customer",
        42,
        3.14,
        True,
        False,
        None,
    ],
)
def test_workflow_request_accepts_json_data(data):
    request = WorkflowExecuteRequest(data=data)

    assert request.data == data


def test_workflow_request_accepts_text_and_structured_data():
    payload = {
        "customer": {"name": "Alex", "email": "alex@example.com"},
        "priority": 2,
    }

    request = WorkflowExecuteRequest(
        input="Process this customer",
        data=payload,
    )

    assert request.input == "Process this customer"
    assert request.data == payload


def test_workflow_request_rejects_missing_input_and_data():
    with pytest.raises(ValidationError):
        WorkflowExecuteRequest()


def test_workflow_request_rejects_empty_text_input():
    with pytest.raises(ValidationError):
        WorkflowExecuteRequest(input="")


def test_workflow_node_result_accepts_structured_output():
    output_data = {"customer_id": 123, "processed": True}

    result = WorkflowNodeExecutionResult(
        node_id="node-1",
        node_type="trigger",
        status="completed",
        output_data=output_data,
    )

    assert result.output_data == output_data
    assert result.output == ""


def test_workflow_execution_response_accepts_structured_output():
    output_data = [{"result": "success"}]

    response = WorkflowExecuteResponse(
        execution_id="run-1",
        workflow_id="workflow-1",
        status="completed",
        output_data=output_data,
    )

    assert response.output_data == output_data

def test_workflow_request_distinguishes_explicit_null_from_missing_data():
    request = WorkflowExecuteRequest(data=None)

    assert request.data is None
    assert "data" in request.model_fields_set


def test_workflow_node_result_distinguishes_explicit_null_output():
    result = WorkflowNodeExecutionResult(
        node_id="node-1",
        node_type="output",
        status="completed",
        output_data=None,
        has_output_data=True,
    )

    assert result.output_data is None
    assert result.has_output_data is True


def test_workflow_node_result_defaults_to_no_structured_output():
    result = WorkflowNodeExecutionResult(
        node_id="node-1",
        node_type="output",
        status="completed",
    )

    assert result.output_data is None
    assert result.has_output_data is False


def test_workflow_response_distinguishes_explicit_null_output():
    response = WorkflowExecuteResponse(
        execution_id="run-1",
        workflow_id="workflow-1",
        status="completed",
        output_data=None,
        has_output_data=True,
    )

    assert response.output_data is None
    assert response.has_output_data is True

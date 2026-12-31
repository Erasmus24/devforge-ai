import sqlite3

import pytest

from app.agents import graph_service
from app.services import execution_store


@pytest.fixture
def temporary_database(tmp_path, monkeypatch):
    """
    Provide an isolated SQLite database for graph workflow tests.
    """

    database_path = tmp_path / "test_graph_workflow.db"

    def get_test_connection():
        connection = sqlite3.connect(
            database_path,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        execution_store,
        "get_database_connection",
        get_test_connection,
    )

    return database_path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_agent", "result_fields"),
    [
        (
            "coding",
            {
                "coding_result": "Coding failed.",
                "coding_execution": {
                    "status": "failure",
                    "error": "Coding failed.",
                },
            },
        ),
        (
            "debugging",
            {
                "coding_result": "Code generated.",
                "debugging_result": "Debugging failed.",
                "coding_execution": {
                    "status": "success",
                },
                "debugging_execution": {
                    "status": "failure",
                    "error": "Debugging failed.",
                },
            },
        ),
    ],
)
async def test_early_agent_failure_records_tests_as_not_run(
    temporary_database,
    monkeypatch,
    failed_agent,
    result_fields,
):
    agent_history = [
        {
            "execution_id": f"{failed_agent}-execution",
            "agent": f"{failed_agent}_agent",
            "status": "failure",
            "duration_seconds": 1.5,
            "error": f"{failed_agent.title()} failed.",
        }
    ]

    graph_result = {
        **result_fields,
        "test_execution_history": [],
        "agent_execution_history": agent_history,
        "retry_count": 0,
        "errors": [f"{failed_agent.title()} failed."],
    }

    async def mock_ainvoke(state):
        return graph_result

    monkeypatch.setattr(
        graph_service.agent_graph,
        "ainvoke",
        mock_ainvoke,
    )

    report = await graph_service.run_coding_workflow(
        "Build and test a Python application."
    )

    assert "- Final test status: NOT RUN" in report
    assert "No Docker execution attempts were recorded." in report

    saved_workflows = execution_store.list_workflow_executions()

    assert len(saved_workflows) == 1

    workflow = execution_store.get_workflow_execution(
        saved_workflows[0]["id"]
    )

    assert workflow is not None
    assert workflow["final_test_status"] == "not_run"
    assert workflow["status"] == "failure"
    assert workflow["test_executions"] == []
    assert len(workflow["agent_executions"]) == 1
    assert workflow["agent_executions"][0]["status"] == "failure"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("test_success", "expected_status", "expected_report"),
    [
        (True, "passed", "PASSED"),
        (False, "failed", "FAILED"),
    ],
)
async def test_executed_docker_tests_preserve_final_status(
    temporary_database,
    monkeypatch,
    test_success,
    expected_status,
    expected_report,
):
    graph_result = {
        "coding_result": "Code generated.",
        "debugging_result": "Debugging completed.",
        "testing_result": "Tests executed.",
        "code_review_result": "Code reviewed.",
        "coding_execution": {"status": "success"},
        "debugging_execution": {"status": "success"},
        "testing_execution": {"status": "success"},
        "test_execution_result": {
            "success": test_success,
            "exit_code": 0 if test_success else 1,
            "timed_out": False,
        },
        "test_execution_history": [
            {
                "attempt": 1,
                "success": test_success,
                "exit_code": 0 if test_success else 1,
                "timed_out": False,
                "output": "Test execution completed.",
            }
        ],
        "agent_execution_history": [
            {
                "execution_id": "coding-execution",
                "agent": "coding_agent",
                "status": "success",
                "duration_seconds": 1.0,
            }
        ],
        "retry_count": 0,
        "errors": [],
    }

    async def mock_ainvoke(state):
        return graph_result

    monkeypatch.setattr(
        graph_service.agent_graph,
        "ainvoke",
        mock_ainvoke,
    )

    report = await graph_service.run_coding_workflow(
        "Build and test a Python application."
    )

    assert f"- Final test status: {expected_report}" in report

    saved_workflows = execution_store.list_workflow_executions()

    assert len(saved_workflows) == 1

    workflow = execution_store.get_workflow_execution(
        saved_workflows[0]["id"]
    )

    assert workflow is not None
    assert workflow["final_test_status"] == expected_status
    assert workflow["test_executions"][0]["success"] == int(test_success)


@pytest.mark.asyncio
async def test_project_files_are_passed_to_graph_initial_state(
    temporary_database,
    monkeypatch,
):
    captured_state = {}

    project_files = {
        "main.py": "def main():\n    return 42\n",
        "services/helper.py": "def helper():\n    return True\n",
    }

    async def mock_ainvoke(state):
        captured_state.update(state)
        return {
            "coding_result": "Project workflow completed.",
            "test_execution_history": [],
            "agent_execution_history": [],
            "retry_count": 0,
            "errors": [],
        }

    monkeypatch.setattr(
        graph_service.agent_graph,
        "ainvoke",
        mock_ainvoke,
    )

    await graph_service.run_coding_workflow(
        "Improve this project.",
        project_files=project_files,
    )

    assert captured_state["user_request"] == "Improve this project."
    assert captured_state["project_files"] == project_files
    assert captured_state["retry_count"] == 0
    assert captured_state["test_execution_history"] == []
    assert captured_state["agent_execution_history"] == []
    assert "project_changes" not in captured_state
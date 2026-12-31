
import pytest

import app.agents.agent_graph as graph_module

from app.agents.agent_graph import (
    MAX_RETRIES,
    route_after_coding,
    route_after_debugging,
    route_after_testing,
    route_after_failure_debugging,
)


def test_successful_coding_routes_to_debugging():
    state = {
        "coding_execution": {"status": "success"}
    }

    assert route_after_coding(state) == "debugging"


def test_failed_coding_routes_to_end():
    state = {
        "coding_execution": {"status": "failure"}
    }

    assert route_after_coding(state) == "end"


def test_missing_coding_status_routes_to_end():
    assert route_after_coding({}) == "end"


def test_successful_debugging_routes_to_testing():
    state = {
        "debugging_execution": {"status": "success"}
    }

    assert route_after_debugging(state) == "testing"


def test_failed_debugging_routes_to_end():
    state = {
        "debugging_execution": {"status": "failure"}
    }

    assert route_after_debugging(state) == "end"


def test_missing_debugging_status_routes_to_end():
    assert route_after_debugging({}) == "end"


def test_successful_tests_route_to_code_review():
    state = {
        "test_execution_result": {
            "success": True,
        },
        "retry_count": 0,
    }

    result = route_after_testing(state)

    assert result == "code_review"


def test_failed_tests_route_to_failure_debugging():
    state = {
        "test_execution_result": {
            "success": False,
        },
        "retry_count": 0,
    }

    result = route_after_testing(state)

    assert result == "test_failure_debugging"


def test_failed_tests_stop_retrying_at_maximum_retries():
    state = {
        "test_execution_result": {
            "success": False,
        },
        "retry_count": MAX_RETRIES,
    }

    result = route_after_testing(state)

    assert result == "code_review"


def test_failed_tests_stop_retrying_after_maximum_retries():
    state = {
        "test_execution_result": {
            "success": False,
        },
        "retry_count": MAX_RETRIES + 1,
    }

    result = route_after_testing(state)

    assert result == "code_review"


def test_missing_execution_result_routes_to_failure_debugging():
    state = {
        "retry_count": 0,
    }

    result = route_after_testing(state)

    assert result == "test_failure_debugging"


def test_missing_retry_count_defaults_to_zero():
    state = {
        "test_execution_result": {
            "success": False,
        },
    }

    result = route_after_testing(state)

    assert result == "test_failure_debugging"


def test_successful_failure_debugging_routes_to_testing():
    state = {
        "test_failure_debugging_execution": {"status": "success"}
    }

    assert route_after_failure_debugging(state) == "testing"


def test_failed_failure_debugging_routes_to_code_review():
    state = {
        "test_failure_debugging_execution": {"status": "failure"}
    }

    assert route_after_failure_debugging(state) == "code_review"


def test_missing_failure_debugging_status_routes_to_code_review():
    state = {}

    assert route_after_failure_debugging(state) == "code_review"
def test_project_failure_debugging_routes_directly_to_code_review():
    state = {
        "project_files": {
            "main.py": "def main(): return 42",
        },
        "test_failure_debugging_execution": {"status": "success"},
    }

    assert route_after_failure_debugging(state) == "code_review"



def _build_graph_with_fake_nodes(
    monkeypatch,
    test_results,
    failure_debugging_status="success",
    coding_status="success",
    debugging_status="success",
):
    calls = []

    async def coding(state):
        calls.append("coding")
        return {
            "coding_result": "def solution(): return 42",
            "coding_execution": {"status": coding_status},
            "agent_execution_history": [
                {"agent": "coding", "status": coding_status}
            ],
        }

    async def debugging(state):
        calls.append("debugging")
        return {
            "debugging_result": "No initial defects found.",
            "debugging_execution": {"status": debugging_status},
            "agent_execution_history": [
                {"agent": "debugging", "status": debugging_status}
            ],
        }

    async def testing(state):
        calls.append("testing")
        success = test_results.pop(0)

        return {
            "testing_result": "Mock test execution",
            "test_execution_result": {
                "success": success,
                "exit_code": 0 if success else 1,
                "output": "Mock output",
                "timed_out": False,
            },
            "agent_execution_history": [
                {"agent": "testing", "status": "success"}
            ],
        }

    async def failure_debugging(state):
        calls.append("test_failure_debugging")

        updates = {
            "test_failure_debugging_execution": {
                "status": failure_debugging_status
            },
            "agent_execution_history": [
                {
                    "agent": "test_failure_debugging",
                    "status": failure_debugging_status,
                }
            ],
        }

        if (
            failure_debugging_status == "success"
            and state.get("project_files") is None
        ):
            updates["retry_count"] = (
                state.get("retry_count", 0) + 1
            )

        return updates

    async def code_review(state):
        calls.append("code_review")
        return {
            "code_review_result": "Mock code review completed.",
            "agent_execution_history": [
                {"agent": "code_review", "status": "success"}
            ],
        }

    monkeypatch.setattr(graph_module, "coding_node", coding)
    monkeypatch.setattr(graph_module, "debugging_node", debugging)
    monkeypatch.setattr(graph_module, "testing_node", testing)
    monkeypatch.setattr(
        graph_module,
        "test_failure_debugging_node",
        failure_debugging,
    )
    monkeypatch.setattr(
        graph_module,
        "code_review_node",
        code_review,
    )

    return graph_module.build_agent_graph(), calls


@pytest.mark.asyncio
async def test_compiled_graph_stops_when_coding_fails(monkeypatch):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [],
        coding_status="failure",
    )

    result = await graph.ainvoke({
        "user_request": "Create a Python solution.",
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == ["coding"]
    assert result["coding_execution"]["status"] == "failure"
    assert len(result["agent_execution_history"]) == 1


@pytest.mark.asyncio
async def test_compiled_graph_stops_when_debugging_fails(monkeypatch):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [],
        debugging_status="failure",
    )

    result = await graph.ainvoke({
        "user_request": "Create a Python solution.",
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == ["coding", "debugging"]
    assert result["debugging_execution"]["status"] == "failure"
    assert len(result["agent_execution_history"]) == 2


@pytest.mark.asyncio
async def test_compiled_graph_completes_when_initial_tests_pass(
    monkeypatch,
):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [True],
    )

    result = await graph.ainvoke({
        "user_request": "Create a Python solution.",
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == [
        "coding",
        "debugging",
        "testing",
        "code_review",
    ]
    assert result["test_execution_result"]["success"] is True
    assert result["retry_count"] == 0
    assert result["code_review_result"] == "Mock code review completed."
    assert len(result["agent_execution_history"]) == 4


@pytest.mark.asyncio
async def test_compiled_graph_retries_and_recovers_after_test_failure(
    monkeypatch,
):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [False, True],
    )

    result = await graph.ainvoke({
        "user_request": "Create a Python solution.",
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == [
        "coding",
        "debugging",
        "testing",
        "test_failure_debugging",
        "testing",
        "code_review",
    ]
    assert result["test_execution_result"]["success"] is True
    assert result["retry_count"] == 1
    assert len(result["agent_execution_history"]) == 6


@pytest.mark.asyncio
async def test_compiled_graph_stops_after_maximum_retries(
    monkeypatch,
):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [False, False, False],
    )

    result = await graph.ainvoke({
        "user_request": "Create a Python solution.",
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == [
        "coding",
        "debugging",
        "testing",
        "test_failure_debugging",
        "testing",
        "test_failure_debugging",
        "testing",
        "code_review",
    ]
    assert result["test_execution_result"]["success"] is False
    assert result["retry_count"] == MAX_RETRIES
    assert len(result["agent_execution_history"]) == 8


@pytest.mark.asyncio
async def test_compiled_project_graph_does_not_retry_unchanged_files(
    monkeypatch,
):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [False],
        failure_debugging_status="success",
    )

    result = await graph.ainvoke({
        "user_request": "Fix the project.",
        "project_files": {
            "main.py": "def main(): return 42",
        },
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == [
        "coding",
        "debugging",
        "testing",
        "test_failure_debugging",
        "code_review",
    ]
    assert result["test_execution_result"]["success"] is False
    assert result["retry_count"] == 0
    assert result["code_review_result"] == "Mock code review completed."

@pytest.mark.asyncio
async def test_compiled_graph_proceeds_to_review_when_failure_debugging_fails(
    monkeypatch,
):
    graph, calls = _build_graph_with_fake_nodes(
        monkeypatch,
        [False],
        failure_debugging_status="failure",
    )

    result = await graph.ainvoke({
        "user_request": "Create a Python solution.",
        "retry_count": 0,
        "agent_execution_history": [],
    })

    assert calls == [
        "coding",
        "debugging",
        "testing",
        "test_failure_debugging",
        "code_review",
    ]
    assert result["test_execution_result"]["success"] is False
    assert result["retry_count"] == 0
    assert result["test_failure_debugging_execution"]["status"] == "failure"
    assert len(result["agent_execution_history"]) == 5

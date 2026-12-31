import pytest

from app.agents import graph_nodes


@pytest.mark.asyncio
async def test_coding_node_records_agent_failure(monkeypatch):
    async def failing_coding_agent(prompt):
        raise RuntimeError("Mock coding failure")

    monkeypatch.setattr(
        graph_nodes,
        "run_coding_agent",
        failing_coding_agent,
    )

    result = await graph_nodes.coding_node({
        "user_request": "Create a Python function.",
        "errors": [],
    })

    assert "coding_result" not in result
    assert result["coding_execution"]["status"] == "failure"
    assert "Mock coding failure" in result["coding_execution"]["error"]
    assert result["current_agent"] == "coding"
    assert len(result["agent_execution_history"]) == 1
    assert result["errors"] == [
        "Coding Agent failed: RuntimeError: Mock coding failure"
    ]


@pytest.mark.asyncio
async def test_debugging_node_records_agent_failure(monkeypatch):
    async def failing_debugging_agent(prompt):
        raise RuntimeError("Mock debugging failure")

    monkeypatch.setattr(
        graph_nodes,
        "run_debugging_agent",
        failing_debugging_agent,
    )

    result = await graph_nodes.debugging_node({
        "coding_result": "def solution(): return 42",
        "errors": [],
    })

    assert "debugging_result" not in result
    assert result["debugging_execution"]["status"] == "failure"
    assert "Mock debugging failure" in result["debugging_execution"]["error"]
    assert result["current_agent"] == "debugging"
    assert len(result["agent_execution_history"]) == 1
    assert result["errors"] == [
        "Debugging Agent failed: RuntimeError: Mock debugging failure"
    ]
@pytest.mark.asyncio
async def test_testing_node_records_successful_execution(monkeypatch):
    from app.services.test_execution_service import TestExecutionResult

    async def mock_testing_agent(prompt):
        return """```python
def test_solution():
    assert solution() == 42
```"""

    def mock_extract_python_code(code):
        if "test_solution" in code:
            return "def test_solution():\n    assert solution() == 42"
        return "def solution():\n    return 42"

    async def mock_execute_python_tests(source_code, test_code, timeout):
        assert source_code == "def solution():\n    return 42"
        assert "test_solution" in test_code
        assert timeout == 30

        return TestExecutionResult(
            success=True,
            exit_code=0,
            output="1 passed",
            timed_out=False,
        )

    monkeypatch.setattr(
        graph_nodes,
        "run_testing_agent",
        mock_testing_agent,
    )
    monkeypatch.setattr(
        graph_nodes,
        "extract_python_code",
        mock_extract_python_code,
    )
    monkeypatch.setattr(
        graph_nodes,
        "execute_python_tests",
        mock_execute_python_tests,
    )

    result = await graph_nodes.testing_node({
        "coding_result": "def solution():\n    return 42",
        "debugging_result": "",
        "test_execution_history": [],
    })

    assert result["source_code"] == "def solution():\n    return 42"
    assert "test_solution" in result["test_code"]
    assert result["test_execution_result"]["success"] is True
    assert result["test_execution_result"]["exit_code"] == 0
    assert len(result["test_execution_history"]) == 1
    assert result["test_execution_history"][0]["attempt"] == 1
    assert result["testing_execution"]["status"] == "success"
    assert result["current_agent"] == "testing"


@pytest.mark.asyncio
async def test_testing_node_records_execution_exception(monkeypatch):
    async def mock_testing_agent(prompt):
        return "```python\ndef test_solution():\n    assert solution() == 42\n```"

    def mock_extract_python_code(code):
        if "test_solution" in code:
            return "def test_solution():\n    assert solution() == 42"
        return "def solution():\n    return 42"

    async def failing_execute_python_tests(source_code, test_code, timeout):
        raise RuntimeError("Mock Docker execution failure")

    monkeypatch.setattr(
        graph_nodes,
        "run_testing_agent",
        mock_testing_agent,
    )
    monkeypatch.setattr(
        graph_nodes,
        "extract_python_code",
        mock_extract_python_code,
    )
    monkeypatch.setattr(
        graph_nodes,
        "execute_python_tests",
        failing_execute_python_tests,
    )

    result = await graph_nodes.testing_node({
        "coding_result": "def solution():\n    return 42",
        "debugging_result": "",
        "test_execution_history": [],
    })

    assert result["test_execution_result"]["success"] is False
    assert "Mock Docker execution failure" in result["test_execution_result"]["output"]
    assert len(result["test_execution_history"]) == 1
    assert result["test_execution_history"][0]["attempt"] == 1
    assert result["testing_execution"]["status"] == "failure"
    assert result["current_agent"] == "testing"
@pytest.mark.asyncio
async def test_test_failure_debugging_node_corrects_code(monkeypatch):
    async def mock_debugging_agent(prompt):
        assert "TEST EXECUTION OUTPUT:" in prompt
        return "```python\ndef solution():\n    return 42\n```"

    def mock_extract_python_code(code):
        return "def solution():\n    return 42"

    monkeypatch.setattr(
        graph_nodes,
        "run_debugging_agent",
        mock_debugging_agent,
    )
    monkeypatch.setattr(
        graph_nodes,
        "extract_python_code",
        mock_extract_python_code,
    )

    result = await graph_nodes.test_failure_debugging_node({
        "coding_result": "def solution(): return 0",
        "source_code": "def solution(): return 0",
        "test_code": "def test_solution(): assert solution() == 42",
        "test_execution_result": {
            "success": False,
            "output": "AssertionError",
        },
        "retry_count": 1,
        "errors": [],
    })

    assert result["coding_result"] == "def solution():\n    return 42"
    assert result["source_code"] == "def solution():\n    return 42"
    assert result["retry_count"] == 2
    assert result["test_failure_debugging_execution"]["status"] == "success"
    assert result["current_agent"] == "test_failure_debugging"


@pytest.mark.asyncio
async def test_test_failure_debugging_node_records_failure(monkeypatch):
    async def failing_debugging_agent(prompt):
        raise RuntimeError("Mock correction failure")

    monkeypatch.setattr(
        graph_nodes,
        "run_debugging_agent",
        failing_debugging_agent,
    )

    result = await graph_nodes.test_failure_debugging_node({
        "coding_result": "def solution(): return 0",
        "source_code": "def solution(): return 0",
        "test_execution_result": {
            "success": False,
            "output": "AssertionError",
        },
        "retry_count": 1,
        "errors": ["Previous error"],
    })

    assert "coding_result" not in result
    assert "retry_count" not in result
    assert result["test_failure_debugging_execution"]["status"] == "failure"
    assert result["current_agent"] == "test_failure_debugging"
    assert result["errors"] == [
        "Previous error",
        "Test Failure Debugging Agent failed: RuntimeError: Mock correction failure",
    ]


@pytest.mark.asyncio
async def test_code_review_node_records_success(monkeypatch):
    async def mock_code_review_agent(prompt):
        assert "ORIGINAL IMPLEMENTATION:" in prompt
        return "Code review completed: implementation looks good."

    monkeypatch.setattr(
        graph_nodes,
        "run_code_review_agent",
        mock_code_review_agent,
    )

    result = await graph_nodes.code_review_node({
        "coding_result": "def solution(): return 42",
        "debugging_result": "No bugs found.",
        "testing_result": "1 passed",
        "errors": [],
    })

    assert result["code_review_result"] == (
        "Code review completed: implementation looks good."
    )
    assert result["code_review_execution"]["status"] == "success"
    assert result["current_agent"] == "code_review"
    assert len(result["agent_execution_history"]) == 1


@pytest.mark.asyncio
async def test_code_review_node_records_failure(monkeypatch):
    async def failing_code_review_agent(prompt):
        raise RuntimeError("Mock review failure")

    monkeypatch.setattr(
        graph_nodes,
        "run_code_review_agent",
        failing_code_review_agent,
    )

    result = await graph_nodes.code_review_node({
        "coding_result": "def solution(): return 42",
        "errors": [],
    })

    assert "code_review_result" not in result
    assert result["code_review_execution"]["status"] == "failure"
    assert result["current_agent"] == "code_review"
    assert result["errors"] == [
        "Code Review Agent failed: RuntimeError: Mock review failure"
    ]
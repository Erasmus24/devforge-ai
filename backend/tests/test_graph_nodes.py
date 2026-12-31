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

@pytest.mark.asyncio
async def test_project_coding_node_includes_project_files(monkeypatch):
    captured_prompt = None

    async def mock_coding_agent(prompt):
        nonlocal captured_prompt
        captured_prompt = prompt
        return """FILE: main.py
```python
def calculate():
    return 42
```"""

    monkeypatch.setattr(
        graph_nodes,
        "run_coding_agent",
        mock_coding_agent,
    )

    project_files = {
        "main.py": "def calculate():\n    return 10",
        "utils.py": "def double(value):\n    return value * 2",
    }

    result = await graph_nodes.coding_node({
        "user_request": "Improve the calculation.",
        "project_files": project_files,
        "errors": [],
    })

    assert "Improve the calculation." in captured_prompt
    assert "main.py" in captured_prompt
    assert "def calculate():" in captured_prompt
    assert "utils.py" in captured_prompt
    assert "def double(value):" in captured_prompt
    assert "untrusted" in captured_prompt.lower()
    assert "FILE: path/to/existing_file.py" in captured_prompt
    assert "COMPLETE replacement" in captured_prompt
    assert result["coding_result"] == (
        """FILE: main.py
```python
def calculate():
    return 42
```"""
    )
    assert result["project_changes"] == {
        "main.py": "def calculate():\n    return 42"
    }
    assert result["coding_execution"]["status"] == "success"
    assert result["current_agent"] == "coding"
    assert len(result["agent_execution_history"]) == 1

@pytest.mark.asyncio
async def test_project_debugging_node_includes_project_files(monkeypatch):
    captured_prompt = None

    async def mock_debugging_agent(prompt):
        nonlocal captured_prompt
        captured_prompt = prompt
        return "Found an integration issue in utils.py."

    monkeypatch.setattr(
        graph_nodes,
        "run_debugging_agent",
        mock_debugging_agent,
    )

    project_files = {
        "main.py": "from utils import calculate",
        "utils.py": "def calculate(): return 10",
    }

    result = await graph_nodes.debugging_node({
        "coding_result": "Updated implementation.",
        "project_files": project_files,
        "errors": [],
    })

    assert "Updated implementation." in captured_prompt
    assert "main.py" in captured_prompt
    assert "from utils import calculate" in captured_prompt
    assert "utils.py" in captured_prompt
    assert "def calculate(): return 10" in captured_prompt
    assert "untrusted" in captured_prompt.lower()
    assert result["debugging_result"] == (
        "Found an integration issue in utils.py."
    )
    assert result["debugging_execution"]["status"] == "success"
    assert result["current_agent"] == "debugging"
    assert len(result["agent_execution_history"]) == 1

@pytest.mark.asyncio
async def test_project_testing_node_executes_project_tests(monkeypatch):
    from app.services.test_execution_service import TestExecutionResult

    captured_prompt = None
    captured_source_files = None
    captured_test_code = None
    captured_timeout = None

    project_files = {
        "main.py": "from utils import double\n\ndef calculate(): return double(21)",
        "utils.py": "def double(value): return value * 2",
    }

    async def mock_testing_agent(prompt):
        nonlocal captured_prompt
        captured_prompt = prompt
        return """```python
def test_calculate():
    from main import calculate
    assert calculate() == 42
```"""

    def mock_extract_python_code(code):
        if "test_calculate" in code:
            return (
                "def test_calculate():\n"
                "    from main import calculate\n"
                "    assert calculate() == 42"
            )
        raise AssertionError("Unexpected source-code extraction")

    async def mock_execute_python_project_tests(
        source_files,
        test_code,
        timeout,
    ):
        nonlocal captured_source_files
        nonlocal captured_test_code
        nonlocal captured_timeout

        captured_source_files = source_files
        captured_test_code = test_code
        captured_timeout = timeout

        return TestExecutionResult(
            success=True,
            exit_code=0,
            output="1 passed",
            timed_out=False,
        )

    async def unexpected_single_file_execution(*args, **kwargs):
        raise AssertionError(
            "Single-file test executor must not be called in project mode."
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
        "execute_python_project_tests",
        mock_execute_python_project_tests,
    )
    monkeypatch.setattr(
        graph_nodes,
        "execute_python_tests",
        unexpected_single_file_execution,
    )

    result = await graph_nodes.testing_node({
        "coding_result": "Updated project implementation.",
        "debugging_result": "No integration issues found.",
        "project_files": project_files,
        "project_changes": {
            "main.py": (
                "def calculate(): return 42"
            ),
        },
        "test_execution_history": [],
    })

    assert "main.py" in captured_prompt
    assert "utils.py" in captured_prompt
    assert captured_source_files == {
        "main.py": "def calculate(): return 42",
        "utils.py": "def double(value): return value * 2",
    }
    assert captured_source_files["main.py"] != project_files["main.py"]
    assert project_files["main.py"] == (
        "from utils import double\n\n"
        "def calculate(): return double(21)"
    )
    assert "test_calculate" in captured_test_code
    assert captured_timeout == 30
    assert "source_code" not in result
    assert result["test_execution_result"]["success"] is True
    assert result["test_execution_result"]["exit_code"] == 0
    assert result["test_execution_result"]["output"] == "1 passed"
    assert len(result["test_execution_history"]) == 1
    assert result["test_execution_history"][0]["attempt"] == 1
    assert result["testing_execution"]["status"] == "success"
    assert result["current_agent"] == "testing"

@pytest.mark.asyncio
async def test_project_testing_node_records_execution_exception(monkeypatch):
    async def mock_testing_agent(prompt):
        return """```python
def test_calculate():
    assert True
```"""

    def mock_extract_python_code(code):
        return "def test_calculate():\n    assert True"

    async def failing_project_execution(source_files, test_code, timeout):
        assert "main.py" in source_files
        assert "test_calculate" in test_code
        assert timeout == 30
        raise RuntimeError("Mock project Docker failure")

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
        "execute_python_project_tests",
        failing_project_execution,
    )

    result = await graph_nodes.testing_node({
        "coding_result": "Updated implementation.",
        "debugging_result": "",
        "project_files": {
            "main.py": "def calculate(): return 42",
        },
        "project_changes": {
            "main.py": "def calculate(): return 43",
        },
        "test_execution_history": [],
    })

    assert "source_code" not in result
    assert result["test_execution_result"]["success"] is False
    assert "Mock project Docker failure" in (
        result["test_execution_result"]["output"]
    )
    assert len(result["test_execution_history"]) == 1
    assert result["test_execution_history"][0]["attempt"] == 1
    assert result["testing_execution"]["status"] == "failure"
    assert result["current_agent"] == "testing"

@pytest.mark.asyncio
async def test_project_testing_node_rejects_missing_project_changes(
    monkeypatch,
):
    async def mock_testing_agent(prompt):
        return """```python
def test_calculate():
    assert True
```"""

    def mock_extract_python_code(code):
        return "def test_calculate():\n    assert True"

    async def unexpected_project_execution(*args, **kwargs):
        raise AssertionError(
            "Project executor must not run without validated changes."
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
        "execute_python_project_tests",
        unexpected_project_execution,
    )

    result = await graph_nodes.testing_node({
        "coding_result": "Updated implementation.",
        "debugging_result": "",
        "project_files": {
            "main.py": "def calculate(): return 42",
        },
        "test_execution_history": [],
    })

    assert result["test_execution_result"]["success"] is False
    assert (
        "Project testing requires validated project changes."
        in result["test_execution_result"]["output"]
    )
    assert len(result["test_execution_history"]) == 1
    assert result["test_execution_history"][0]["success"] is False
    assert (
        "Project testing requires validated project changes."
        in result["test_execution_history"][0]["output"]
    )
    assert result["testing_execution"]["status"] == "failure"
    assert result["current_agent"] == "testing"

@pytest.mark.asyncio
async def test_project_failure_debugging_node_returns_analysis_without_retry(
    monkeypatch,
):
    captured_prompt = None
    original_coding_result = "Updated implementation."
    original_project_files = {
        "main.py": "from utils import calculate",
        "utils.py": "def calculate(): return 0",
    }

    async def mock_debugging_agent(prompt):
        nonlocal captured_prompt
        captured_prompt = prompt
        return (
            "File: utils.py\n"
            "Problem: Incorrect return value.\n"
            "Correction: Return the expected calculated value."
        )

    def unexpected_extraction(code):
        raise AssertionError(
            "Project failure debugging must not extract replacement code."
        )

    monkeypatch.setattr(
        graph_nodes,
        "run_debugging_agent",
        mock_debugging_agent,
    )
    monkeypatch.setattr(
        graph_nodes,
        "extract_python_code",
        unexpected_extraction,
    )

    result = await graph_nodes.test_failure_debugging_node({
        "coding_result": original_coding_result,
        "project_files": original_project_files,
        "test_code": "def test_calculate(): assert calculate() == 42",
        "test_execution_result": {
            "success": False,
            "output": "AssertionError: expected 42, got 0",
        },
        "retry_count": 1,
        "errors": [],
    })

    assert "main.py" in captured_prompt
    assert "utils.py" in captured_prompt
    assert "from utils import calculate" in captured_prompt
    assert "def calculate(): return 0" in captured_prompt
    assert "test_calculate" in captured_prompt
    assert "expected 42, got 0" in captured_prompt

    assert result["test_failure_analysis"].startswith("File: utils.py")
    # The node returns only updates; LangGraph preserves these
    # existing state fields when it merges the update.
    assert "coding_result" not in result
    assert "project_files" not in result
    assert "source_code" not in result
    assert "retry_count" not in result
    assert result["test_failure_debugging_execution"]["status"] == "success"
    assert result["current_agent"] == "test_failure_debugging"

@pytest.mark.asyncio
async def test_project_code_review_includes_complete_project_context(
    monkeypatch,
):
    captured_prompt = None

    async def mock_code_review_agent(prompt):
        nonlocal captured_prompt
        captured_prompt = prompt
        return "Review completed with actionable project findings."

    monkeypatch.setattr(
        graph_nodes,
        "run_code_review_agent",
        mock_code_review_agent,
    )

    result = await graph_nodes.code_review_node({
        "coding_result": "Updated implementation across project files.",
        "debugging_result": "Resolved an import issue in utils.py.",
        "testing_result": "1 test failed: expected 42, got 0.",
        "test_failure_analysis": (
            "File: utils.py\n"
            "Problem: Incorrect return value.\n"
            "Correction: Return the expected calculated value."
        ),
        "project_files": {
            "main.py": "from utils import calculate",
            "utils.py": "def calculate(): return 0",
        },
        "agent_execution_history": [],
    })

    assert "main.py" in captured_prompt
    assert "utils.py" in captured_prompt
    assert "from utils import calculate" in captured_prompt
    assert "def calculate(): return 0" in captured_prompt
    assert "Updated implementation across project files." in captured_prompt
    assert "Resolved an import issue in utils.py." in captured_prompt
    assert "1 test failed: expected 42, got 0." in captured_prompt
    assert "Incorrect return value." in captured_prompt
    assert "Correction:" in captured_prompt
    assert "file-by-file" in captured_prompt.lower()

    assert result["code_review_result"] == (
        "Review completed with actionable project findings."
    )
    assert result["code_review_execution"]["status"] == "success"
    assert result["current_agent"] == "code_review"
    assert len(result["agent_execution_history"]) == 1

import asyncio

from app.evaluation.code_evaluator import (
    evaluate_python_code,
)
from app.services.test_execution_service import (
    TestExecutionResult as ExecutionResult,
)


def test_code_evaluator_passes_when_docker_tests_pass(
    monkeypatch,
):
    async def mock_execute_python_tests(
        source_code,
        test_code,
        timeout,
    ):
        assert "def add" in source_code
        assert "test_add" in test_code

        return ExecutionResult(
            success=True,
            exit_code=0,
            output="1 passed",
            timed_out=False,
        )

    monkeypatch.setattr(
        "app.evaluation.code_evaluator.execute_python_tests",
        mock_execute_python_tests,
    )

    response = """
    ```python
    def add(a, b):
        return a + b
    ```
    """

    test_code = """
    from solution import add

    def test_add():
        assert add(2, 3) == 5
    """

    result = asyncio.run(
        evaluate_python_code(
            response=response,
            test_code=test_code,
        )
    )

    assert result.passed is True
    assert result.exit_code == 0
    assert result.timed_out is False
    assert "def add" in result.extracted_code


def test_code_evaluator_fails_when_docker_tests_fail(
    monkeypatch,
):
    async def mock_execute_python_tests(
        source_code,
        test_code,
        timeout,
    ):
        return ExecutionResult(
            success=False,
            exit_code=1,
            output="AssertionError",
            timed_out=False,
        )

    monkeypatch.setattr(
        "app.evaluation.code_evaluator.execute_python_tests",
        mock_execute_python_tests,
    )

    response = """
    def add(a, b):
        return a - b
    """

    test_code = """
    from solution import add

    def test_add():
        assert add(2, 3) == 5
    """

    result = asyncio.run(
        evaluate_python_code(
            response=response,
            test_code=test_code,
        )
    )

    assert result.passed is False
    assert result.exit_code == 1
    assert "AssertionError" in result.output


def test_code_evaluator_handles_empty_response():
    result = asyncio.run(
        evaluate_python_code(
            response="",
            test_code="",
        )
    )

    assert result.passed is False
    assert result.error is not None
    assert "empty" in result.error.lower()
    assert result.extracted_code is None

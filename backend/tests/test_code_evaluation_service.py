
import asyncio

from app.evaluation.code_evaluation_service import (
    run_code_correctness_evaluations,
)


def test_code_evaluation_service_runs_all_cases(monkeypatch):
    async def mock_coding_agent(prompt):
        if "factorial" in prompt.lower():
            return """
```python
def factorial(n):
    if not isinstance(n, int):
        raise TypeError("Integer required")
    if n < 0:
        raise ValueError("Negative numbers are invalid")
    if n == 0:
        return 1
    return n * factorial(n - 1)
```
"""
        return """
```python
def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b
```
"""

    async def mock_testing_agent(prompt):
        return """
```python
from solution import factorial

def test_factorial():
    assert factorial(5) == 120
```
"""

    async def mock_evaluate_python_code(
        response,
        test_code,
        timeout=30,
    ):
        assert response.strip()
        assert "def test_" in test_code

        class MockResult:
            passed = True
            exit_code = 0
            output = "1 passed"
            timed_out = False
            error = None
            extracted_code = response

        return MockResult()

    monkeypatch.setattr(
        "app.evaluation.code_evaluation_service.run_coding_agent",
        mock_coding_agent,
    )

    monkeypatch.setattr(
        "app.evaluation.code_evaluation_service.run_testing_agent",
        mock_testing_agent,
    )

    monkeypatch.setattr(
        "app.evaluation.code_evaluation_service.evaluate_python_code",
        mock_evaluate_python_code,
    )

    results = asyncio.run(
        run_code_correctness_evaluations()
    )

    assert len(results) == 2
    assert all(result.passed for result in results)
    assert all(result.generated_code for result in results)
    assert all(result.generated_tests for result in results)


def test_code_evaluation_service_handles_agent_failure(
    monkeypatch,
):
    async def mock_coding_agent(prompt):
        raise RuntimeError("Simulated Coding Agent failure")

    monkeypatch.setattr(
        "app.evaluation.code_evaluation_service.run_coding_agent",
        mock_coding_agent,
    )

    results = asyncio.run(
        run_code_correctness_evaluations()
    )

    assert len(results) == 2
    assert all(not result.passed for result in results)
    assert all("Simulated Coding Agent failure" in result.error
               for result in results)

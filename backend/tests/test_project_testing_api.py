
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import ai
from app.services.test_execution_service import (
    TestExecutionResult as ExecutionResult,
)


app = FastAPI()
app.include_router(ai.router)

client = TestClient(app)


def test_project_testing_endpoint_generates_and_executes_tests(
    monkeypatch,
):
    captured = {}

    async def fake_testing_agent(prompt):
        captured["prompt"] = prompt

        return """
Testing objective: Verify calculator endpoints.

```python
import pytest
from main import app
from fastapi.testclient import TestClient

client = TestClient(app)

def test_add():
    response = client.post(
        "/add",
        json={"a": 2, "b": 3},
    )
    assert response.status_code == 200
    assert response.json()["result"] == 5
```
"""

    async def fake_project_execution(
        source_files,
        test_code,
        timeout,
    ):
        captured["source_files"] = source_files
        captured["test_code"] = test_code
        captured["timeout"] = timeout

        return ExecutionResult(
            success=True,
            exit_code=0,
            output="1 passed",
            timed_out=False,
        )

    monkeypatch.setattr(
        ai,
        "run_testing_agent",
        fake_testing_agent,
    )

    monkeypatch.setattr(
        ai,
        "execute_python_project_tests",
        fake_project_execution,
    )

    response = client.post(
        "/api/ai/testing/execute",
        json={
            "objective": "Test the calculator API.",
            "project_files": {
                "main.py": (
                    "from fastapi import FastAPI\n"
                    "app = FastAPI()\n"
                ),
            },
            "timeout": 45,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "generated_response" in data
    assert "generated_tests" in data
    assert "execution" in data

    assert "def test_add" in data["generated_tests"]

    assert data["execution"]["success"] is True
    assert data["execution"]["exit_code"] == 0
    assert data["execution"]["output"] == "1 passed"

    assert "Test the calculator API" in captured["prompt"]
    assert captured["source_files"]["main.py"].startswith(
        "from fastapi import FastAPI"
    )
    assert "def test_add" in captured["test_code"]
    assert captured["timeout"] == 45


def test_project_testing_endpoint_runs_real_docker_execution(
    monkeypatch,
):
    """
    Test the complete API pipeline using a mocked AI response
    and the real Docker project execution service.
    """

    async def fake_testing_agent(prompt):
        return """
Testing objective: Test the calculator API.

```python
import pytest

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_add_positive_numbers():
    response = client.post(
        "/add",
        json={"a": 10, "b": 5},
    )

    assert response.status_code == 200
    assert response.json()["result"] == 15


def test_add_negative_numbers():
    response = client.post(
        "/add",
        json={"a": -10, "b": -5},
    )

    assert response.status_code == 200
    assert response.json()["result"] == -15


def test_add_floating_point_numbers():
    response = client.post(
        "/add",
        json={"a": 0.1, "b": 0.2},
    )

    assert response.status_code == 200
    assert response.json()["result"] == pytest.approx(0.3)


def test_subtract_numbers():
    response = client.post(
        "/subtract",
        json={"a": 10, "b": 4},
    )

    assert response.status_code == 200
    assert response.json()["result"] == 6


def test_subtract_negative_numbers():
    response = client.post(
        "/subtract",
        json={"a": -10, "b": -5},
    )

    assert response.status_code == 200
    assert response.json()["result"] == -5


def test_add_missing_field():
    response = client.post(
        "/add",
        json={"a": 10},
    )

    assert response.status_code == 422


def test_subtract_missing_field():
    response = client.post(
        "/subtract",
        json={"a": 10},
    )

    assert response.status_code == 422


def test_add_invalid_payload():
    response = client.post(
        "/add",
        json={"a": "invalid", "b": 5},
    )

    assert response.status_code == 422
```
"""

    monkeypatch.setattr(
        ai,
        "run_testing_agent",
        fake_testing_agent,
    )

    response = client.post(
        "/api/ai/testing/execute",
        json={
            "objective": (
                "Test all calculator API endpoints, "
                "including invalid inputs."
            ),
            "project_files": {
                "calculator.py": """
def add(a, b):
    return a + b


def subtract(a, b):
    return a - b
""",
                "main.py": """
from fastapi import FastAPI
from pydantic import BaseModel

from calculator import add, subtract

app = FastAPI()


class CalculationRequest(BaseModel):
    a: float
    b: float


@app.post("/add")
def addition(request: CalculationRequest):
    return {"result": add(request.a, request.b)}


@app.post("/subtract")
def subtraction(request: CalculationRequest):
    return {"result": subtract(request.a, request.b)}
""",
            },
            "timeout": 60,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "generated_tests" in data
    assert "execution" in data

    execution = data["execution"]

    assert execution["success"] is True
    assert execution["exit_code"] == 0
    assert execution["timed_out"] is False
    assert "8 passed" in execution["output"]

    assert "test_add_positive_numbers" in data["generated_tests"]
    assert "test_subtract_numbers" in data["generated_tests"]


def test_project_testing_endpoint_handles_agent_failure(
    monkeypatch,
):
    async def fake_testing_agent(prompt):
        raise RuntimeError("Simulated AI provider failure")

    monkeypatch.setattr(
        ai,
        "run_testing_agent",
        fake_testing_agent,
    )

    response = client.post(
        "/api/ai/testing/execute",
        json={
            "objective": "Test the calculator API.",
            "project_files": {
                "main.py": "print('hello')",
            },
        },
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Testing Agent could not generate project tests."
    )


def test_project_testing_endpoint_validates_required_fields():
    response = client.post(
        "/api/ai/testing/execute",
        json={
            "objective": "Test the calculator API.",
        },
    )

    assert response.status_code == 422


def test_project_testing_endpoint_rejects_empty_objective():
    response = client.post(
        "/api/ai/testing/execute",
        json={
            "objective": "",
            "project_files": {
                "main.py": "print('hello')",
            },
        },
    )

    assert response.status_code == 422


def test_project_testing_endpoint_rejects_invalid_timeout():
    response = client.post(
        "/api/ai/testing/execute",
        json={
            "objective": "Test the calculator API.",
            "project_files": {
                "main.py": "print('hello')",
            },
            "timeout": 100,
        },
    )

    assert response.status_code == 422

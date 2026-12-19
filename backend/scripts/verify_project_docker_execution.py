
import asyncio
import sys

from pathlib import Path

# Add the backend directory to Python's import path.
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.test_execution_service import (
    execute_python_project_tests,
)


PROJECT_FILES = {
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
}


GENERATED_TESTS = """
import pytest

from fastapi.testclient import TestClient
from main import app


client = TestClient(app)


def test_add_positive_numbers():
    response = client.post("/add", json={"a": 10, "b": 5})
    assert response.status_code == 200
    assert response.json()["result"] == 15


def test_add_negative_numbers():
    response = client.post("/add", json={"a": -10, "b": -5})
    assert response.status_code == 200
    assert response.json()["result"] == -15


def test_add_floating_point_numbers():
    response = client.post("/add", json={"a": 0.1, "b": 0.2})
    assert response.status_code == 200
    assert response.json()["result"] == pytest.approx(0.3)


def test_subtract_numbers():
    response = client.post("/subtract", json={"a": 10, "b": 4})
    assert response.status_code == 200
    assert response.json()["result"] == 6


def test_subtract_negative_numbers():
    response = client.post("/subtract", json={"a": -10, "b": -5})
    assert response.status_code == 200
    assert response.json()["result"] == -5


def test_add_missing_field():
    response = client.post("/add", json={"a": 10})
    assert response.status_code == 422


def test_subtract_missing_field():
    response = client.post("/subtract", json={"a": 10})
    assert response.status_code == 422


def test_add_invalid_payload():
    response = client.post("/add", json={"a": "invalid", "b": 5})
    assert response.status_code == 422
"""


async def main():
    print("=" * 60)
    print("DEVFORGE AI - DOCKER PROJECT TEST")
    print("=" * 60)

    result = await execute_python_project_tests(
        source_files=PROJECT_FILES,
        test_code=GENERATED_TESTS,
        timeout=60,
    )

    print("\nExecution status:", "PASSED" if result.success else "FAILED")
    print("Exit code:", result.exit_code)
    print("Timed out:", result.timed_out)

    print("\nPYTEST OUTPUT")
    print("-" * 60)
    print(result.output)

    if not result.success:
        raise SystemExit(1)

    print("\nDocker multi-file project execution verified.")


if __name__ == "__main__":
    asyncio.run(main())

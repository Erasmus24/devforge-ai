import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api import ai as ai_api


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_coding_workflow_returns_generated_answer(
    client,
    monkeypatch,
):
    received = {}

    async def mock_run_coding_workflow(prompt):
        received["prompt"] = prompt
        return "Generated coding workflow response."

    monkeypatch.setattr(
        ai_api,
        "run_coding_workflow",
        mock_run_coding_workflow,
    )

    response = client.post(
        "/api/ai/workflow/coding",
        json={
            "prompt": "Build a Python REST API.",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Generated coding workflow response."
    }
    assert received["prompt"] == "Build a Python REST API."


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "A" * 12001},
    ],
)
def test_coding_workflow_rejects_invalid_prompt(
    client,
    monkeypatch,
    payload,
):
    called = False

    async def mock_run_coding_workflow(prompt):
        nonlocal called
        called = True
        return "Unexpected response."

    monkeypatch.setattr(
        ai_api,
        "run_coding_workflow",
        mock_run_coding_workflow,
    )

    response = client.post(
        "/api/ai/workflow/coding",
        json=payload,
    )

    assert response.status_code == 422
    assert called is False


def test_coding_workflow_returns_503_when_execution_fails(
    client,
    monkeypatch,
):
    async def mock_run_coding_workflow(prompt):
        raise RuntimeError("Workflow execution failed.")

    monkeypatch.setattr(
        ai_api,
        "run_coding_workflow",
        mock_run_coding_workflow,
    )

    response = client.post(
        "/api/ai/workflow/coding",
        json={
            "prompt": "Build a Python REST API.",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The LangGraph coding workflow "
        "is currently unavailable."
    )
def test_coding_workflow_accepts_project_files(
    client,
    monkeypatch,
):
    received = {}

    async def mock_run_coding_workflow(prompt, project_files=None):
        received["prompt"] = prompt
        received["project_files"] = project_files
        return "Project workflow completed."

    monkeypatch.setattr(
        ai_api,
        "run_coding_workflow",
        mock_run_coding_workflow,
    )

    project_files = {
        "main.py": "def main():\n    return 42\n",
        "services/helper.py": "def helper():\n    return True\n",
    }

    response = client.post(
        "/api/ai/workflow/coding",
        json={
            "prompt": "Review and improve this project.",
            "project_files": project_files,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Project workflow completed."
    }
    assert received["prompt"] == "Review and improve this project."
    assert received["project_files"] == project_files


@pytest.mark.parametrize(
    "project_files",
    [
        {},
        {"../outside.py": "print('unsafe')"},
        {"main.txt": "not a Python file"},
        {"folder\\main.py": "print('unsafe')"},
        {"test_generated.py": "print('reserved')"},
    ],
)
def test_coding_workflow_rejects_invalid_project_files(
    client,
    monkeypatch,
    project_files,
):
    called = False

    async def mock_run_coding_workflow(prompt, project_files=None):
        nonlocal called
        called = True
        return "Unexpected response."

    monkeypatch.setattr(
        ai_api,
        "run_coding_workflow",
        mock_run_coding_workflow,
    )

    response = client.post(
        "/api/ai/workflow/coding",
        json={
            "prompt": "Review this project.",
            "project_files": project_files,
        },
    )

    assert response.status_code == 422
    assert called is False

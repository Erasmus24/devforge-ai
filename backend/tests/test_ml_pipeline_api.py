from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import ml_pipeline as pipeline_api


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def pipeline_payload():
    return {
        "dataset_id": "test-dataset-001",
        "nodes": [
            {
                "id": "dataset-1",
                "type": "mlNode",
                "data": {
                    "type": "dataset",
                    "label": "Dataset",
                    "config": {"target_column": "churn"},
                },
            },
            {
                "id": "classification-1",
                "type": "mlNode",
                "data": {
                    "type": "classification",
                    "label": "Classification",
                    "config": {
                        "algorithm": "random_forest",
                        "target_column": "churn",
                    },
                },
            },
            {
                "id": "trainer-1",
                "type": "mlNode",
                "data": {
                    "type": "trainer",
                    "label": "Model Trainer",
                    "config": {"random_state": "42"},
                },
            },
        ],
        "edges": [
            {
                "id": "edge-1",
                "source": "dataset-1",
                "target": "classification-1",
            },
            {
                "id": "edge-2",
                "source": "classification-1",
                "target": "trainer-1",
            },
        ],
    }


def test_pipeline_endpoint_success(
    client,
    monkeypatch,
    pipeline_payload,
):
    now = datetime.now(timezone.utc)

    expected_response = {
        "execution_id": "pipeline-test-001",
        "status": "completed",
        "dataset_id": "test-dataset-001",
        "execution_order": [
            "dataset-1",
            "classification-1",
            "trainer-1",
        ],
        "node_results": [
            {
                "node_id": "dataset-1",
                "node_type": "dataset",
                "label": "Dataset",
                "status": "completed",
                "message": "Dataset loaded successfully.",
                "details": {"rows": 60},
                "started_at": now,
                "completed_at": now,
            },
            {
                "node_id": "classification-1",
                "node_type": "classification",
                "label": "Classification",
                "status": "completed",
                "message": "Classification task configured.",
                "details": {"algorithm": "random_forest"},
                "started_at": now,
                "completed_at": now,
            },
            {
                "node_id": "trainer-1",
                "node_type": "trainer",
                "label": "Model Trainer",
                "status": "completed",
                "message": "Model trained successfully.",
                "details": {"train_rows": 48, "test_rows": 12},
                "started_at": now,
                "completed_at": now,
            },
        ],
        "logs": ["Pipeline execution completed."],
        "model": {
            "model_id": "model-test-001",
            "model_name": "devforge-model",
        },
        "metrics": {"accuracy": 0.92},
        "started_at": now,
        "completed_at": now,
        "message": "Pipeline executed successfully.",
    }

    calls = []

    def mock_execute_pipeline(request):
        calls.append(request)
        return expected_response

    monkeypatch.setattr(
        pipeline_api,
        "execute_pipeline",
        mock_execute_pipeline,
    )

    response = client.post(
        "/api/ai/model-studio/pipeline/execute",
        json=pipeline_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["execution_id"] == "pipeline-test-001"
    assert data["status"] == "completed"
    assert data["dataset_id"] == "test-dataset-001"
    assert data["execution_order"] == [
        "dataset-1",
        "classification-1",
        "trainer-1",
    ]
    assert data["model"]["model_id"] == "model-test-001"
    assert data["metrics"]["accuracy"] == 0.92
    assert len(data["node_results"]) == 3
    assert len(calls) == 1


def test_pipeline_endpoint_structured_failure(
    client,
    monkeypatch,
    pipeline_payload,
):
    now = datetime.now(timezone.utc)

    expected_response = {
        "execution_id": "pipeline-failed-001",
        "status": "failed",
        "dataset_id": "test-dataset-001",
        "execution_order": ["dataset-1", "classification-1"],
        "node_results": [
            {
                "node_id": "dataset-1",
                "node_type": "dataset",
                "label": "Dataset",
                "status": "completed",
                "message": "Dataset loaded successfully.",
                "details": {},
                "started_at": now,
                "completed_at": now,
            },
            {
                "node_id": "classification-1",
                "node_type": "classification",
                "label": "Classification",
                "status": "failed",
                "message": "Target column not found.",
                "details": {},
                "started_at": now,
                "completed_at": now,
            },
            {
                "node_id": "trainer-1",
                "node_type": "trainer",
                "label": "Model Trainer",
                "status": "skipped",
                "message": "Skipped because an upstream node failed.",
                "details": {},
                "started_at": None,
                "completed_at": None,
            },
        ],
        "logs": ["Pipeline failed at Classification."],
        "model": None,
        "metrics": {},
        "started_at": now,
        "completed_at": now,
        "message": "Pipeline execution failed.",
    }

    monkeypatch.setattr(
        pipeline_api,
        "execute_pipeline",
        lambda request: expected_response,
    )

    response = client.post(
        "/api/ai/model-studio/pipeline/execute",
        json=pipeline_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "failed"
    assert data["model"] is None
    assert data["node_results"][1]["status"] == "failed"
    assert data["node_results"][2]["status"] == "skipped"


def test_pipeline_endpoint_rejects_missing_dataset_id(
    client,
    pipeline_payload,
):
    pipeline_payload.pop("dataset_id")

    response = client.post(
        "/api/ai/model-studio/pipeline/execute",
        json=pipeline_payload,
    )

    assert response.status_code == 422


def test_pipeline_endpoint_rejects_missing_nodes(
    client,
    pipeline_payload,
):
    pipeline_payload.pop("nodes")

    response = client.post(
        "/api/ai/model-studio/pipeline/execute",
        json=pipeline_payload,
    )

    assert response.status_code == 422

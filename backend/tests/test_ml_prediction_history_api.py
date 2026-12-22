import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import ml_prediction_history


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        "app.main.ensure_mlflow_storage",
        lambda: None,
    )
    monkeypatch.setattr(
        "app.main.initialize_deployment_database",
        lambda: None,
    )
    monkeypatch.setattr(
        "app.main.initialize_prediction_history_database",
        lambda: None,
    )
    monkeypatch.setattr(
        "app.main.restore_active_deployments",
        lambda: {"restored": 0, "failed": 0},
    )

    with TestClient(app) as test_client:
        yield test_client


def test_list_prediction_history_returns_records(client, monkeypatch):
    records = [
        {
            "prediction_id": "prediction-001",
            "deployment_id": "deployment-001",
            "status": "SUCCEEDED",
            "predictions": [35, 45],
        }
    ]

    def fake_list(**kwargs):
        assert kwargs == {
            "deployment_id": None,
            "limit": 100,
            "offset": 0,
        }
        return records

    monkeypatch.setattr(
        ml_prediction_history.history,
        "list_prediction_history",
        fake_list,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/"
    )

    assert response.status_code == 200
    assert response.json() == {
        "items": records,
        "count": 1,
        "limit": 100,
        "offset": 0,
    }


def test_list_prediction_history_supports_filtering_and_pagination(
    client,
    monkeypatch,
):
    def fake_list(**kwargs):
        assert kwargs == {
            "deployment_id": "deployment-001",
            "limit": 25,
            "offset": 50,
        }
        return []

    monkeypatch.setattr(
        ml_prediction_history.history,
        "list_prediction_history",
        fake_list,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/",
        params={
            "deployment_id": "deployment-001",
            "limit": 25,
            "offset": 50,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "count": 0,
        "limit": 25,
        "offset": 50,
    }


def test_list_prediction_history_rejects_invalid_limit(client):
    response = client.get(
        "/api/ai/model-studio/predictions/",
        params={"limit": 501},
    )

    assert response.status_code == 422


def test_list_prediction_history_rejects_negative_offset(client):
    response = client.get(
        "/api/ai/model-studio/predictions/",
        params={"offset": -1},
    )

    assert response.status_code == 422


def test_list_prediction_history_handles_service_errors(
    client,
    monkeypatch,
):
    def fake_list(**kwargs):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        ml_prediction_history.history,
        "list_prediction_history",
        fake_list,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve prediction history."
    )


def test_get_prediction_history_returns_record(client, monkeypatch):
    record = {
        "prediction_id": "prediction-001",
        "deployment_id": "deployment-001",
        "model_name": "devforge-model",
        "model_version": "1",
        "status": "SUCCEEDED",
        "input_records": [{"feature_a": 10}],
        "predictions": [35],
    }

    monkeypatch.setattr(
        ml_prediction_history.history,
        "get_prediction_record",
        lambda prediction_id: record,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/prediction-001"
    )

    assert response.status_code == 200
    assert response.json() == record


def test_get_prediction_history_returns_404_when_missing(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        ml_prediction_history.history,
        "get_prediction_record",
        lambda prediction_id: None,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/unknown"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Prediction history record not found."
    )


def test_get_prediction_history_handles_service_errors(
    client,
    monkeypatch,
):
    def fake_get(prediction_id):
        raise RuntimeError("Database unavailable.")

    monkeypatch.setattr(
        ml_prediction_history.history,
        "get_prediction_record",
        fake_get,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/prediction-001"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to retrieve prediction history."
    )


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": -1},
        {"offset": "invalid"},
    ],
)
def test_list_prediction_history_rejects_invalid_pagination_values(
    client,
    params,
):
    response = client.get(
        "/api/ai/model-studio/predictions/",
        params=params,
    )

    assert response.status_code == 422


def test_list_prediction_history_accepts_maximum_limit(
    client,
    monkeypatch,
):
    def fake_list(**kwargs):
        assert kwargs == {
            "deployment_id": None,
            "limit": 500,
            "offset": 0,
        }
        return []

    monkeypatch.setattr(
        ml_prediction_history.history,
        "list_prediction_history",
        fake_list,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/",
        params={"limit": 500},
    )

    assert response.status_code == 200
    assert response.json()["limit"] == 500


def test_list_prediction_history_preserves_empty_deployment_filter(
    client,
    monkeypatch,
):
    def fake_list(**kwargs):
        assert kwargs == {
            "deployment_id": "",
            "limit": 100,
            "offset": 0,
        }
        return []

    monkeypatch.setattr(
        ml_prediction_history.history,
        "list_prediction_history",
        fake_list,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/",
        params={"deployment_id": ""},
    )

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "count": 0,
        "limit": 100,
        "offset": 0,
    }


def test_get_prediction_history_handles_whitespace_identifier(
    client,
    monkeypatch,
):
    received_ids = []

    def fake_get(prediction_id):
        received_ids.append(prediction_id)
        return None

    monkeypatch.setattr(
        ml_prediction_history.history,
        "get_prediction_record",
        fake_get,
    )

    response = client.get(
        "/api/ai/model-studio/predictions/%20%20%20"
    )

    assert response.status_code == 404
    assert received_ids == ["   "]
    assert response.json()["detail"] == (
        "Prediction history record not found."
    )

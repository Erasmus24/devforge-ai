from datetime import datetime, timezone

import pandas as pd
import pytest

from app.models.ml_pipeline import (
    PipelineEdgeInput,
    PipelineExecutionRequest,
    PipelineNodeData,
    PipelineNodeInput,
)
from app.models.ml_training import ModelTrainingResponse
from app.services.dataset_service import DatasetError
from app.services import ml_pipeline_service


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "feature": [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "target": [
            "yes", "no", "yes", "no",
            "yes", "no", "yes", "no",
        ],
    })


def make_node(node_id, node_type, config=None):
    return PipelineNodeInput(
        id=node_id,
        type="mlNode",
        data=PipelineNodeData(
            type=node_type,
            label=node_type.capitalize(),
            category="test",
            config=config or {},
        ),
    )


def make_request():
    nodes = [
        make_node(
            "dataset-1",
            "dataset",
            {"target_column": "target"},
        ),
        make_node(
            "missing-1",
            "missing",
            {
                "strategy": "mean",
                "columns": "feature",
            },
        ),
        make_node(
            "classification-1",
            "classification",
            {
                "algorithm": "decision_tree",
                "target_column": "target",
            },
        ),
        make_node(
            "trainer-1",
            "trainer",
            {"random_state": "42"},
        ),
        make_node(
            "save-1",
            "save",
            {"model_name": "pipeline-test"},
        ),
    ]

    edges = [
        PipelineEdgeInput(
            id=f"edge-{index}",
            source=source,
            target=target,
        )
        for index, (source, target) in enumerate([
            ("dataset-1", "missing-1"),
            ("missing-1", "classification-1"),
            ("classification-1", "trainer-1"),
            ("trainer-1", "save-1"),
        ])
    ]

    return PipelineExecutionRequest(
        dataset_id="test-dataset",
        nodes=nodes,
        edges=edges,
    )


def make_training_response():
    return ModelTrainingResponse(
        model_id="test-model-id",
        model_name="pipeline-test",
        task="classification",
        algorithm="decision_tree",
        target_column="target",
        train_rows=6,
        test_rows=2,
        feature_columns=["feature"],
        metrics={"accuracy": 1.0},
        artifact_filename="model.joblib",
        created_at=datetime.now(timezone.utc),
        message="Model trained and saved successfully.",
    )


def test_pipeline_executes_connected_classification_graph(
    monkeypatch,
    sample_dataframe,
):
    original_dataframe = sample_dataframe.copy(deep=True)
    captured = {}

    monkeypatch.setattr(
        ml_pipeline_service,
        "_read_dataframe",
        lambda dataset_id: sample_dataframe.copy(deep=True),
    )

    def fake_train(request, dataframe):
        captured["request"] = request
        captured["dataframe"] = dataframe.copy(deep=True)
        return make_training_response()

    monkeypatch.setattr(
        ml_pipeline_service,
        "train_model_on_dataframe",
        fake_train,
    )

    result = ml_pipeline_service.execute_pipeline(make_request())

    assert result.status == "completed"
    assert result.execution_order == [
        "dataset-1",
        "missing-1",
        "classification-1",
        "trainer-1",
        "save-1",
    ]

    assert all(
        node.status == "completed"
        for node in result.node_results
    )

    assert result.model["model_id"] == "test-model-id"
    assert result.metrics["accuracy"] == 1.0

    # The missing value was handled before training.
    assert captured["dataframe"]["feature"].isna().sum() == 0

    # The original DataFrame was not modified.
    pd.testing.assert_frame_equal(
        sample_dataframe,
        original_dataframe,
    )

    assert captured["request"].task == "classification"
    assert captured["request"].algorithm == "decision_tree"
    assert captured["request"].target_column == "target"


def test_trainer_target_column_overrides_classification_target(
    monkeypatch,
    sample_dataframe,
):
    dataframe = sample_dataframe.copy(deep=True)
    dataframe["trainer_target"] = [
        "A", "B", "A", "B", "A", "B", "A", "B",
    ]

    request = make_request()
    trainer = next(
        node for node in request.nodes if node.id == "trainer-1"
    )
    trainer.data.config["target_column"] = "trainer_target"

    captured = {}

    monkeypatch.setattr(
        ml_pipeline_service,
        "_read_dataframe",
        lambda dataset_id: dataframe.copy(deep=True),
    )

    def fake_train(training_request, training_dataframe):
        captured["request"] = training_request
        return make_training_response()

    monkeypatch.setattr(
        ml_pipeline_service,
        "train_model_on_dataframe",
        fake_train,
    )

    result = ml_pipeline_service.execute_pipeline(request)

    assert result.status == "completed"
    assert captured["request"].target_column == "trainer_target"


def test_trainer_requires_explicit_target_column(
    monkeypatch,
    sample_dataframe,
):
    request = make_request()

    dataset = next(
        node for node in request.nodes if node.id == "dataset-1"
    )
    dataset.data.config.pop("target_column", None)

    classification = next(
        node for node in request.nodes
        if node.id == "classification-1"
    )
    classification.data.config["target_column"] = ""

    trainer = next(
        node for node in request.nodes if node.id == "trainer-1"
    )
    trainer.data.config.pop("target_column", None)

    monkeypatch.setattr(
        ml_pipeline_service,
        "_read_dataframe",
        lambda dataset_id: sample_dataframe.copy(deep=True),
    )

    def unexpected_training(*args, **kwargs):
        pytest.fail("Training must not start without a target column.")

    monkeypatch.setattr(
        ml_pipeline_service,
        "train_model_on_dataframe",
        unexpected_training,
    )

    result = ml_pipeline_service.execute_pipeline(request)

    assert result.status == "failed"

    trainer_result = next(
        node for node in result.node_results
        if node.node_id == "trainer-1"
    )

    assert trainer_result.status == "failed"
    assert "Select a target column" in trainer_result.message


def test_pipeline_rejects_cyclic_graph():
    request = make_request()

    request.edges.append(
        PipelineEdgeInput(
            id="edge-cycle",
            source="save-1",
            target="dataset-1",
        )
    )

    with pytest.raises(DatasetError, match="cycle"):
        ml_pipeline_service._validate_graph(request)


def test_pipeline_rejects_unsupported_node():
    request = make_request()

    request.nodes.append(
        make_node("clustering-1", "clustering")
    )

    with pytest.raises(
        DatasetError,
        match="Unsupported pipeline node types",
    ):
        ml_pipeline_service._validate_graph(request)


def test_pipeline_reports_node_failure_and_skips_remaining_nodes(
    monkeypatch,
    sample_dataframe,
):
    monkeypatch.setattr(
        ml_pipeline_service,
        "_read_dataframe",
        lambda dataset_id: sample_dataframe.copy(deep=True),
    )

    request = make_request()

    request.nodes[1] = make_node(
        "missing-1",
        "missing",
        {
            "strategy": "mean",
            "columns": "unknown_column",
        },
    )

    result = ml_pipeline_service.execute_pipeline(request)

    assert result.status == "failed"
    assert "not found" in result.node_results[1].message
    assert result.node_results[2].status == "skipped"
    assert result.node_results[3].status == "skipped"
    assert result.node_results[4].status == "skipped"


def test_pipeline_rejects_unreachable_nodes():
    request = make_request()

    request.edges = request.edges[:-1]

    with pytest.raises(
        DatasetError,
        match="connected to the dataset",
    ):
        ml_pipeline_service._validate_graph(request)

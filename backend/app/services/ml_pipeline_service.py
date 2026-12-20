import logging
import uuid

from collections import deque
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from app.models.ml_pipeline import (
    PipelineExecutionRequest,
    PipelineExecutionResponse,
    PipelineNodeInput,
    PipelineNodeResult,
)
from app.models.ml_training import ModelTrainingRequest
from app.services.dataset_service import (
    DatasetError,
    _read_dataframe,
)
from app.services.ml_training_service import (
    train_model_on_dataframe,
)


logger = logging.getLogger(__name__)

SUPPORTED_NODE_TYPES = {
    "dataset",
    "preview",
    "profiler",
    "missing",
    "duplicates",
    "encoding",
    "scaling",
    "split",
    "classification",
    "regression",
    "trainer",
    "evaluator",
    "save",
}

PREPROCESSING_NODE_TYPES = {
    "missing",
    "duplicates",
    "encoding",
    "scaling",
    "split",
}


def _node_type(node: PipelineNodeInput) -> str:
    """Resolve the semantic node type from its ID or node data."""

    prefix = node.id.split("-", 1)[0].lower()
    configured_type = node.data.type.strip().lower()

    if prefix in SUPPORTED_NODE_TYPES:
        return prefix

    return configured_type


def _config(node: PipelineNodeInput) -> dict[str, Any]:
    return node.data.config or {}


def _selected_columns(
    config: dict[str, Any],
    dataframe: pd.DataFrame,
) -> list[str]:
    raw_columns = config.get("columns", "")

    if isinstance(raw_columns, list):
        columns = [str(value).strip() for value in raw_columns]
    elif isinstance(raw_columns, str) and raw_columns.strip():
        columns = [
            value.strip()
            for value in raw_columns.split(",")
            if value.strip()
        ]
    else:
        columns = []

    if not columns:
        return dataframe.columns.tolist()

    missing = [
        column for column in columns
        if column not in dataframe.columns
    ]

    if missing:
        raise DatasetError(
            f"Configured columns were not found: {', '.join(missing)}."
        )

    return columns


def _validate_graph(request: PipelineExecutionRequest):
    nodes = request.nodes
    edges = request.edges

    node_map = {}

    for node in nodes:
        if node.id in node_map:
            raise DatasetError(
                f"Duplicate pipeline node ID: '{node.id}'."
            )

        node_map[node.id] = node

    if len(nodes) > 50 or len(edges) > 100:
        raise DatasetError(
            "The pipeline exceeds the supported graph size."
        )

    types = {
        node_id: _node_type(node)
        for node_id, node in node_map.items()
    }

    unsupported = [
        node_id
        for node_id, node_type in types.items()
        if node_type not in SUPPORTED_NODE_TYPES
    ]

    if unsupported:
        raise DatasetError(
            "Unsupported pipeline node types: "
            + ", ".join(unsupported)
        )

    dataset_nodes = [
        node_id for node_id, value in types.items()
        if value == "dataset"
    ]

    task_nodes = [
        node_id for node_id, value in types.items()
        if value in {"classification", "regression"}
    ]

    trainer_nodes = [
        node_id for node_id, value in types.items()
        if value == "trainer"
    ]

    save_nodes = [
        node_id for node_id, value in types.items()
        if value == "save"
    ]

    if len(dataset_nodes) != 1:
        raise DatasetError(
            "A pipeline must contain exactly one dataset node."
        )

    if len(task_nodes) != 1:
        raise DatasetError(
            "A pipeline must contain exactly one classification "
            "or regression node."
        )

    if len(trainer_nodes) != 1:
        raise DatasetError(
            "A pipeline must contain exactly one trainer node."
        )

    if len(save_nodes) > 1:
        raise DatasetError(
            "A pipeline can contain at most one save node."
        )

    adjacency = {node_id: [] for node_id in node_map}
    indegree = {node_id: 0 for node_id in node_map}
    seen_edges = set()

    for edge in edges:
        source = edge.source
        target = edge.target

        if source not in node_map or target not in node_map:
            raise DatasetError(
                f"Edge '{edge.id}' references an unknown node."
            )

        if source == target:
            raise DatasetError(
                "A pipeline cannot contain self-referencing edges."
            )

        pair = (source, target)

        if pair in seen_edges:
            raise DatasetError(
                f"Duplicate edge detected: '{source}' to '{target}'."
            )

        seen_edges.add(pair)
        adjacency[source].append(target)
        indegree[target] += 1

    # Kahn's algorithm: deterministic topological ordering.
    queue = deque([
        node_id for node_id in node_map
        if indegree[node_id] == 0
    ])

    execution_order = []

    while queue:
        node_id = queue.popleft()
        execution_order.append(node_id)

        for target in adjacency[node_id]:
            indegree[target] -= 1

            if indegree[target] == 0:
                queue.append(target)

    if len(execution_order) != len(node_map):
        raise DatasetError(
            "The pipeline contains a cycle. "
            "Remove the circular connection before execution."
        )

    dataset_id = dataset_nodes[0]

    # Every node must be reachable from the dataset node.
    reachable = set()
    pending = [dataset_id]

    while pending:
        current = pending.pop()

        if current in reachable:
            continue

        reachable.add(current)
        pending.extend(adjacency[current])

    unreachable = set(node_map) - reachable

    if unreachable:
        raise DatasetError(
            "Every pipeline node must be connected to the dataset. "
            "Unreachable nodes: " + ", ".join(sorted(unreachable))
        )

    task_id = task_nodes[0]
    trainer_id = trainer_nodes[0]

    if task_id not in reachable:
        raise DatasetError("The model task is not reachable.")

    if trainer_id not in reachable:
        raise DatasetError("The trainer is not reachable.")

    # Require a directed path from the task node to the trainer.
    task_reachable = set()
    pending = [task_id]

    while pending:
        current = pending.pop()

        if current in task_reachable:
            continue

        task_reachable.add(current)
        pending.extend(adjacency[current])

    if trainer_id not in task_reachable:
        raise DatasetError(
            "The trainer must be downstream of the classification "
            "or regression node."
        )

    order_positions = {
        node_id: index
        for index, node_id in enumerate(execution_order)
    }

    for node_id, node_type in types.items():
        if (
            node_type in PREPROCESSING_NODE_TYPES
            and order_positions[node_id] > order_positions[trainer_id]
        ):
            raise DatasetError(
                f"Preprocessing node '{node_id}' must execute "
                "before the trainer."
            )

    for node_id, node_type in types.items():
        if node_type in {"evaluator", "save"}:
            if order_positions[node_id] < order_positions[trainer_id]:
                raise DatasetError(
                    f"Node '{node_id}' must execute after the trainer."
                )

    return node_map, types, adjacency, execution_order


def _apply_missing_values(
    dataframe: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    strategy = str(config.get("strategy", "mean")).lower()
    columns = _selected_columns(config, dataframe)

    if strategy == "drop_rows":
        before = len(dataframe)
        result = dataframe.dropna(subset=columns).copy()

        return result, {
            "strategy": strategy,
            "columns": columns,
            "rows_removed": before - len(result),
        }

    result = dataframe.copy(deep=True)

    if strategy == "mean":
        for column in columns:
            if pd.api.types.is_numeric_dtype(result[column]):
                value = result[column].mean()

                if pd.notna(value):
                    result[column] = result[column].fillna(value)

    elif strategy == "median":
        for column in columns:
            if pd.api.types.is_numeric_dtype(result[column]):
                value = result[column].median()

                if pd.notna(value):
                    result[column] = result[column].fillna(value)

    elif strategy == "mode":
        for column in columns:
            modes = result[column].mode(dropna=True)

            if not modes.empty:
                result[column] = result[column].fillna(modes.iloc[0])

    else:
        raise DatasetError(
            f"Unsupported missing-value strategy: '{strategy}'."
        )

    return result, {
        "strategy": strategy,
        "columns": columns,
        "remaining_missing_values": int(result[columns].isna().sum().sum()),
    }


def _apply_duplicates(
    dataframe: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    columns = _selected_columns(config, dataframe)

    raw_columns = config.get("columns", "")
    subset = columns if raw_columns else None

    before = len(dataframe)
    result = dataframe.drop_duplicates(subset=subset).copy()

    return result, {
        "columns": subset or dataframe.columns.tolist(),
        "rows_removed": before - len(result),
        "remaining_rows": len(result),
    }


def execute_pipeline(
    request: PipelineExecutionRequest,
) -> PipelineExecutionResponse:
    """Validate and execute a connected Model Studio ML pipeline."""

    execution_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc)

    logs = []
    node_results = []
    model_result = None
    metrics = {}

    def log(message: str):
        logs.append(
            f"{datetime.now(timezone.utc).isoformat()} - {message}"
        )

    try:
        node_map, types, adjacency, execution_order = (
            _validate_graph(request)
        )

        log("Pipeline graph validation completed.")

        dataframe = None
        task = None
        algorithm = None
        target_column = None
        test_size = 0.2
        random_state = 42
        training_completed = False

        for index, node_id in enumerate(execution_order):
            node = node_map[node_id]
            node_type = types[node_id]
            config = _config(node)

            node_started = datetime.now(timezone.utc)
            details = {}
            message = "Node executed successfully."

            try:
                if node_type == "dataset":
                    configured_dataset_id = config.get("dataset_id")

                    if (
                        configured_dataset_id
                        and configured_dataset_id != request.dataset_id
                    ):
                        raise DatasetError(
                            "The dataset node ID does not match "
                            "the requested dataset."
                        )

                    dataframe = _read_dataframe(request.dataset_id)

                    if not isinstance(dataframe, pd.DataFrame):
                        raise DatasetError(
                            "The dataset could not be loaded as a DataFrame."
                        )

                    # Target selection belongs to the task or trainer node.
                    # Loading a dataset must not assume a column named "target".

                    details = {
                        "dataset_id": request.dataset_id,
                        "rows": len(dataframe),
                        "columns": dataframe.columns.tolist(),
                    }

                    message = "Dataset loaded successfully."

                elif node_type == "preview":
                    if dataframe is None:
                        raise DatasetError(
                            "The dataset must be loaded before preview."
                        )

                    try:
                        limit = int(config.get("rows", 10))
                    except (TypeError, ValueError):
                        limit = 10

                    limit = max(1, min(limit, 100))

                    details = {
                        "rows": len(dataframe),
                        "columns": dataframe.columns.tolist(),
                        "preview": dataframe.head(limit).to_dict(
                            orient="records"
                        ),
                    }

                    message = "Dataset preview generated."

                elif node_type == "profiler":
                    if dataframe is None:
                        raise DatasetError(
                            "The dataset must be loaded before profiling."
                        )

                    details = {
                        "rows": len(dataframe),
                        "columns": len(dataframe.columns),
                        "column_names": dataframe.columns.tolist(),
                        "missing_values": {
                            str(column): int(value)
                            for column, value in dataframe.isna().sum().items()
                        },
                        "duplicate_rows": int(
                            dataframe.duplicated().sum()
                        ),
                        "dtypes": {
                            str(column): str(value)
                            for column, value in dataframe.dtypes.items()
                        },
                    }

                    message = "Dataset profiling completed."

                elif node_type == "missing":
                    if dataframe is None:
                        raise DatasetError(
                            "The dataset must be loaded before preprocessing."
                        )

                    dataframe, details = _apply_missing_values(
                        dataframe,
                        config,
                    )

                    message = "Missing-value preprocessing completed."

                elif node_type == "duplicates":
                    if dataframe is None:
                        raise DatasetError(
                            "The dataset must be loaded before preprocessing."
                        )

                    dataframe, details = _apply_duplicates(
                        dataframe,
                        config,
                    )

                    message = "Duplicate-row removal completed."

                elif node_type == "encoding":
                    strategy = str(
                        config.get("strategy", "one_hot")
                    ).lower()

                    if strategy != "one_hot":
                        raise DatasetError(
                            "The pipeline currently supports one_hot "
                            "encoding only."
                        )

                    details = {
                        "strategy": strategy,
                        "execution": (
                            "Encoding is fitted by the trainer on "
                            "training data only."
                        ),
                    }

                    message = "One-hot encoding configured for training."

                elif node_type == "scaling":
                    strategy = str(
                        config.get("strategy", "standard")
                    ).lower()

                    if strategy != "standard":
                        raise DatasetError(
                            "The pipeline currently supports standard "
                            "scaling only."
                        )

                    details = {
                        "strategy": strategy,
                        "execution": (
                            "Scaling is fitted by the trainer on "
                            "training data only."
                        ),
                    }

                    message = "Standard scaling configured for training."

                elif node_type == "split":
                    try:
                        test_size = float(
                            config.get("test_size", 0.2)
                        )
                        random_state = int(
                            config.get("random_state", 42)
                        )
                    except (TypeError, ValueError) as exc:
                        raise DatasetError(
                            "The split node contains invalid settings."
                        ) from exc

                    if not 0 < test_size < 0.5:
                        raise DatasetError(
                            "The split test_size must be greater than "
                            "0 and less than 0.5."
                        )

                    if random_state < 0:
                        raise DatasetError(
                            "The split random_state cannot be negative."
                        )

                    details = {
                        "test_size": test_size,
                        "random_state": random_state,
                        "execution": (
                            "The trainer performs the actual split "
                            "before fitting preprocessing."
                        ),
                    }

                    message = "Train/test split configured."

                elif node_type in {"classification", "regression"}:
                    task = node_type
                    algorithm = str(
                        config.get("algorithm", "random_forest")
                    ).lower()

                    target_column = str(
                        config.get("target_column") or target_column or ""
                    ).strip()

                    details = {
                        "task": task,
                        "algorithm": algorithm,
                        "target_column": target_column,
                    }

                    message = f"{task.capitalize()} task configured."

                elif node_type == "trainer":
                    if dataframe is None:
                        raise DatasetError(
                            "The dataset is not available to the trainer."
                        )

                    if task is None or algorithm is None:
                        raise DatasetError(
                            "A classification or regression node "
                            "must execute before the trainer."
                        )

                    trainer_target_column = str(
                        config.get("target_column") or target_column or ""
                    ).strip()

                    if not trainer_target_column:
                        raise DatasetError(
                            "Select a target column in the Model Trainer "
                            "or Classification/Regression node."
                        )

                    if trainer_target_column not in dataframe.columns:
                        raise DatasetError(
                            f"Target column '{trainer_target_column}' "
                            "was not found in the connected dataset. "
                            "Choose an available dataset column."
                        )

                    target_column = trainer_target_column

                    try:
                        trainer_random_state = int(
                            config.get("random_state", random_state)
                        )
                    except (TypeError, ValueError) as exc:
                        raise DatasetError(
                            "The trainer random_state is invalid."
                        ) from exc

                    if trainer_random_state < 0:
                        raise DatasetError(
                            "The trainer random_state cannot be negative."
                        )

                    save_node = next(
                        (
                            candidate
                            for candidate in node_map.values()
                            if types[candidate.id] == "save"
                        ),
                        None,
                    )

                    model_name = (
                        str(_config(save_node).get(
                            "model_name",
                            "devforge-model",
                        ))
                        if save_node
                        else "devforge-model"
                    )

                    training_request = ModelTrainingRequest(
                        dataset_id=request.dataset_id,
                        task=task,
                        algorithm=algorithm,
                        target_column=target_column,
                        test_size=test_size,
                        random_state=trainer_random_state,
                        model_name=model_name,
                    )

                    trained_model = train_model_on_dataframe(
                        training_request,
                        dataframe,
                    )

                    model_result = trained_model.model_dump(mode="json")
                    metrics = trained_model.metrics
                    training_completed = True

                    details = {
                        "model_id": trained_model.model_id,
                        "model_name": trained_model.model_name,
                        "task": trained_model.task,
                        "algorithm": trained_model.algorithm,
                        "train_rows": trained_model.train_rows,
                        "test_rows": trained_model.test_rows,
                        "feature_columns": trained_model.feature_columns,
                        "metrics": trained_model.metrics,
                    }

                    message = "Model trained and persisted successfully."

                elif node_type == "evaluator":
                    if not training_completed:
                        raise DatasetError(
                            "The evaluator requires a completed training node."
                        )

                    details = {
                        "metrics": metrics,
                        "model_id": model_result["model_id"],
                    }

                    message = "Training metrics retrieved successfully."

                elif node_type == "save":
                    if not training_completed:
                        raise DatasetError(
                            "The save node requires a completed training node."
                        )

                    details = {
                        "model_id": model_result["model_id"],
                        "model_name": model_result["model_name"],
                        "artifact_filename": model_result[
                            "artifact_filename"
                        ],
                        "execution": (
                            "The trainer persisted the model artifact."
                        ),
                    }

                    message = "Saved model artifact verified."

                node_completed = datetime.now(timezone.utc)

                node_results.append(
                    PipelineNodeResult(
                        node_id=node_id,
                        node_type=node_type,
                        label=node.data.label,
                        status="completed",
                        message=message,
                        details=details,
                        started_at=node_started,
                        completed_at=node_completed,
                    )
                )

                log(f"Completed {node_type} node: {node_id}.")

            except Exception as exc:
                logger.exception(
                    "Pipeline node '%s' failed.",
                    node_id,
                )

                node_completed = datetime.now(timezone.utc)
                error_message = (
                    str(exc)
                    if isinstance(exc, DatasetError)
                    else "The node execution failed. Check the backend logs."
                )

                node_results.append(
                    PipelineNodeResult(
                        node_id=node_id,
                        node_type=node_type,
                        label=node.data.label,
                        status="failed",
                        message=error_message,
                        details={},
                        started_at=node_started,
                        completed_at=node_completed,
                    )
                )

                log(f"Failed {node_type} node: {node_id}. {error_message}")

                for skipped_id in execution_order[index + 1:]:
                    skipped_node = node_map[skipped_id]

                    node_results.append(
                        PipelineNodeResult(
                            node_id=skipped_id,
                            node_type=types[skipped_id],
                            label=skipped_node.data.label,
                            status="skipped",
                            message="Skipped because an earlier node failed.",
                            details={},
                        )
                    )

                completed_at = datetime.now(timezone.utc)

                return PipelineExecutionResponse(
                    execution_id=execution_id,
                    status="failed",
                    dataset_id=request.dataset_id,
                    execution_order=execution_order,
                    node_results=node_results,
                    logs=logs,
                    model=model_result,
                    metrics=metrics,
                    started_at=started_at,
                    completed_at=completed_at,
                    message=f"Pipeline failed at node '{node_id}'.",
                )

        completed_at = datetime.now(timezone.utc)
        log("Pipeline execution completed successfully.")

        return PipelineExecutionResponse(
            execution_id=execution_id,
            status="completed",
            dataset_id=request.dataset_id,
            execution_order=execution_order,
            node_results=node_results,
            logs=logs,
            model=model_result,
            metrics=metrics,
            started_at=started_at,
            completed_at=completed_at,
            message="ML pipeline executed successfully.",
        )

    except DatasetError as exc:
        completed_at = datetime.now(timezone.utc)
        log(f"Pipeline validation failed: {exc}")

        return PipelineExecutionResponse(
            execution_id=execution_id,
            status="failed",
            dataset_id=request.dataset_id,
            execution_order=[],
            node_results=[],
            logs=logs,
            model=None,
            metrics={},
            started_at=started_at,
            completed_at=completed_at,
            message=str(exc),
        )

    except Exception:
        logger.exception("Unexpected ML pipeline execution error.")

        completed_at = datetime.now(timezone.utc)
        log("Pipeline failed because of an unexpected backend error.")

        return PipelineExecutionResponse(
            execution_id=execution_id,
            status="failed",
            dataset_id=request.dataset_id,
            execution_order=[],
            node_results=[],
            logs=logs,
            model=None,
            metrics={},
            started_at=started_at,
            completed_at=completed_at,
            message="An unexpected pipeline execution error occurred.",
        )

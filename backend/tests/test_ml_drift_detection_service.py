import math

import pytest

from app.services import ml_drift_detection_service as drift


def test_calculate_psi_identical_distributions():
    result = drift._calculate_psi(
        [0.25, 0.50, 0.25],
        [0.25, 0.50, 0.25],
    )

    assert result == pytest.approx(0.0, abs=1e-10)


def test_calculate_psi_detects_distribution_change():
    result = drift._calculate_psi(
        [0.50, 0.30, 0.20],
        [0.10, 0.30, 0.60],
    )

    assert result > 0.25


def test_calculate_psi_handles_zero_frequency_bins():
    result = drift._calculate_psi(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    )

    assert math.isfinite(result)
    assert result > 0


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "LOW"),
        (0.0999, "LOW"),
        (0.10, "MODERATE"),
        (0.2499, "MODERATE"),
        (0.25, "SIGNIFICANT"),
        (0.50, "SIGNIFICANT"),
    ],
)
def test_classify_drift(score, expected):
    assert drift._classify_drift(score) == expected


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        ([0.5, 0.5], [0.2]),
        ([], []),
        ([0.0, 0.0], [0.5, 0.5]),
        ([0.5, 0.5], [0.0, 0.0]),
        ([float("nan"), 0.5], [0.5, 0.5]),
        ([float("inf"), 0.5], [0.5, 0.5]),
        ([0.5, -0.1], [0.5, 0.5]),
        ([0.5, 0.5], [0.5, -0.1]),
    ],
)
def test_calculate_psi_rejects_invalid_distributions(expected, actual):
    with pytest.raises(ValueError):
        drift._calculate_psi(expected, actual)
def numeric_baseline():
    return {
        "missing_rate": 0.0,
        "invalid_numeric_rate": 0.0,
        "bin_edges": [0.0, 10.0, 20.0],
        "bin_counts": [50, 50],
    }


def test_compare_numeric_feature_stable_distribution():
    baseline = numeric_baseline()

    result = drift._compare_numeric_feature(
        baseline,
        [2, 4, 6, 8, 12, 14, 16, 18],
    )

    assert result["sample_count"] == 8
    assert result["observed_count"] == 8
    assert result["psi"] == pytest.approx(0.0, abs=1e-10)
    assert result["drift_level"] == "LOW"
    assert result["production_statistics"]["minimum"] == 2.0
    assert result["production_statistics"]["maximum"] == 18.0


def test_compare_numeric_feature_detects_distribution_shift():
    baseline = numeric_baseline()

    result = drift._compare_numeric_feature(
        baseline,
        [2, 3, 4, 5, 6, 7, 8, 9, 30, 35],
    )

    assert result["psi"] > 0
    assert result["production_distribution"]["overflow_count"] == 2


def test_compare_numeric_feature_counts_missing_and_invalid_values():
    baseline = numeric_baseline()

    result = drift._compare_numeric_feature(
        baseline,
        [2, None, "invalid", float("nan"), float("inf"), True],
    )

    assert result["sample_count"] == 6
    assert result["observed_count"] == 1
    assert result["missing_count"] == 1
    assert result["invalid_count"] == 4
    assert result["production_missing_rate"] == pytest.approx(1 / 6)
    assert result["production_invalid_rate"] == pytest.approx(4 / 6)
    assert result["drift_level"] == "SIGNIFICANT"


def test_compare_numeric_feature_detects_missing_rate_drift():
    baseline = numeric_baseline()
    baseline["missing_rate"] = 0.10

    result = drift._compare_numeric_feature(
        baseline,
        [1, 2, None, None, None, None],
    )

    assert result["missing_rate_delta"] == pytest.approx(0.5666666666666667)
    assert result["drift_level"] == "SIGNIFICANT"


def test_compare_numeric_feature_handles_empty_baseline_histogram():
    baseline = {
        "missing_rate": 0.0,
        "invalid_numeric_rate": 0.0,
        "bin_edges": [],
        "bin_counts": [],
    }

    result = drift._compare_numeric_feature(
        baseline,
        [None, None, None, 5],
    )

    assert result["psi"] is None
    assert result["observed_count"] == 1
    assert result["missing_rate_delta"] == pytest.approx(0.75)
    assert result["drift_level"] == "SIGNIFICANT"


def test_compare_numeric_feature_returns_insufficient_data_for_empty_sample():
    result = drift._compare_numeric_feature(
        numeric_baseline(),
        [],
    )

    assert result["sample_count"] == 0
    assert result["psi"] is None
    assert result["drift_level"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize(
    "baseline",
    [
        {
            "missing_rate": 1.5,
            "invalid_numeric_rate": 0.0,
            "bin_edges": [0, 10],
            "bin_counts": [10],
        },
        {
            "missing_rate": 0.0,
            "invalid_numeric_rate": -0.1,
            "bin_edges": [0, 10],
            "bin_counts": [10],
        },
        {
            "missing_rate": 0.0,
            "invalid_numeric_rate": 0.0,
            "bin_edges": [0, 10],
            "bin_counts": [0],
        },
        {
            "missing_rate": 0.0,
            "invalid_numeric_rate": 0.0,
            "bin_edges": [0, 10, 20],
            "bin_counts": [10],
        },
    ],
)
def test_compare_numeric_feature_rejects_invalid_baseline(baseline):
    with pytest.raises(ValueError):
        drift._compare_numeric_feature(baseline, [5])


def test_compare_numeric_feature_detects_underflow():
    result = drift._compare_numeric_feature(
        numeric_baseline(),
        [-5, 2, 4, 6],
    )

    assert result["production_distribution"]["underflow_count"] == 1


def test_compare_numeric_feature_rejects_non_increasing_bin_edges():
    baseline = numeric_baseline()
    baseline["bin_edges"] = [0, 10, 10]

    with pytest.raises(ValueError, match="histogram edges"):
        drift._compare_numeric_feature(baseline, [5])

def categorical_baseline():
    return {
        "missing_rate": 0.0,
        "category_counts": {
            "Johannesburg": 50,
            "Pretoria": 50,
        },
        "other_count": 0,
    }


def test_compare_categorical_feature_stable_distribution():
    result = drift._compare_categorical_feature(
        categorical_baseline(),
        ["Johannesburg"] * 5 + ["Pretoria"] * 5,
    )

    assert result["sample_count"] == 10
    assert result["observed_count"] == 10
    assert result["missing_count"] == 0
    assert result["psi"] == pytest.approx(0.0, abs=1e-6)
    assert result["drift_level"] == "LOW"


def test_compare_categorical_feature_detects_distribution_shift():
    result = drift._compare_categorical_feature(
        categorical_baseline(),
        ["Johannesburg"] * 9 + ["Pretoria"],
    )

    assert result["psi"] > 0.25
    assert result["drift_score"] > 0.25
    assert result["drift_level"] == "SIGNIFICANT"


def test_compare_categorical_feature_groups_unseen_categories():
    result = drift._compare_categorical_feature(
        categorical_baseline(),
        ["Johannesburg", "Cape Town", "Durban"],
    )

    assert result["production_distribution"] == {
        "Johannesburg": 1,
        "Pretoria": 0,
        "__other__": 2,
    }
    assert result["psi"] > 0
    assert result["drift_level"] in {"MODERATE", "SIGNIFICANT"}


def test_compare_categorical_feature_counts_missing_values():
    result = drift._compare_categorical_feature(
        categorical_baseline(),
        [
            "Johannesburg",
            None,
            float("nan"),
            float("inf"),
        ],
    )

    assert result["sample_count"] == 4
    assert result["observed_count"] == 1
    assert result["missing_count"] == 3
    assert result["production_missing_rate"] == pytest.approx(0.75)
    assert result["missing_rate_delta"] == pytest.approx(0.75)
    assert result["production_distribution"]["Johannesburg"] == 1


def test_compare_categorical_feature_detects_missing_rate_drift():
    baseline = categorical_baseline()
    baseline["missing_rate"] = 0.10

    result = drift._compare_categorical_feature(
        baseline,
        ["Johannesburg", None, None, None],
    )

    assert result["production_missing_rate"] == pytest.approx(0.75)
    assert result["missing_rate_delta"] == pytest.approx(0.65)
    assert result["drift_score"] >= 0.65
    assert result["drift_level"] == "SIGNIFICANT"


def test_compare_categorical_feature_handles_empty_training_categories():
    baseline = {
        "missing_rate": 1.0,
        "category_counts": {},
        "other_count": 0,
    }

    result = drift._compare_categorical_feature(
        baseline,
        [None, None],
    )

    assert result["sample_count"] == 2
    assert result["observed_count"] == 0
    assert result["psi"] is None
    assert result["drift_level"] == "LOW"


def test_compare_categorical_feature_returns_insufficient_data_for_empty_sample():
    result = drift._compare_categorical_feature(
        categorical_baseline(),
        [],
    )

    assert result["sample_count"] == 0
    assert result["psi"] is None
    assert result["drift_level"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize(
    ("baseline", "message"),
    [
        (
            {"category_counts": [], "other_count": 0},
            "Categorical baseline counts are invalid.",
        ),
        (
            {"category_counts": {"A": True}, "other_count": 0},
            "Categorical baseline contains invalid counts.",
        ),
        (
            {"category_counts": {"A": -1}, "other_count": 0},
            "Categorical baseline contains invalid counts.",
        ),
        (
            {"category_counts": {"A": float("nan")}, "other_count": 0},
            "Categorical baseline contains invalid counts.",
        ),
        (
            {"category_counts": {"A": 10}, "other_count": -1},
            "Categorical baseline other_count is invalid.",
        ),
        (
            {"category_counts": {"A": 10}, "other_count": True},
            "Categorical baseline other_count is invalid.",
        ),
        (
            {"category_counts": {"A": 10}, "other_count": float("inf")},
            "Categorical baseline other_count is invalid.",
        ),
        (
            {"category_counts": {"A": 10}, "other_count": 0, "missing_rate": 1.5},
            "Categorical baseline missing rate is invalid.",
        ),
    ],
)
def test_compare_categorical_feature_rejects_invalid_baseline(
    baseline,
    message,
):
    with pytest.raises(ValueError, match=message):
        drift._compare_categorical_feature(baseline, ["A"])


def test_compare_categorical_feature_preserves_training_other_bucket():
    baseline = {
        "missing_rate": 0.0,
        "category_counts": {"A": 50, "B": 30},
        "other_count": 20,
    }

    result = drift._compare_categorical_feature(
        baseline,
        ["A", "B", "C", "D"],
    )

    assert result["production_distribution"] == {
        "A": 1,
        "B": 1,
        "__other__": 2,
    }
    assert result["psi"] is not None

# Integration-test helpers

import json
from uuid import uuid4

from app.services import (
    ml_deployment_service as deployments,
    ml_prediction_history_service as history,
    mlflow_tracking_service as tracking,
)


@pytest.fixture
def drift_environment(tmp_path, monkeypatch):
    database_dir = tmp_path / "model_studio"
    database_path = database_dir / "deployments.db"
    model_storage = tmp_path / "models"

    monkeypatch.setattr(deployments, "DATABASE_DIR", database_dir)
    monkeypatch.setattr(deployments, "DATABASE_PATH", database_path)
    monkeypatch.setattr(drift, "MODEL_STORAGE", model_storage)

    deployments.initialize_deployment_database()
    history.initialize_prediction_history_database()

    model_id = str(uuid4())
    deployment_id = "test-deployment-001"
    model_name = "Test-Drift-Model"
    model_version = "1"
    run_id = "test-mlflow-run-001"

    model_directory = model_storage / model_id
    model_directory.mkdir(parents=True)

    baseline = {
        "schema_version": 1,
        "model_id": model_id,
        "created_at": "2026-12-21T10:00:00+00:00",
        "training_rows": 100,
        "feature_columns": ["age", "city"],
        "features": {
            "age": {
                "feature_type": "numeric",
                "missing_rate": 0.0,
                "invalid_numeric_rate": 0.0,
                "bin_edges": [0.0, 50.0, 100.0],
                "bin_counts": [50, 50],
            },
            "city": {
                "feature_type": "categorical",
                "missing_rate": 0.0,
                "category_counts": {
                    "Johannesburg": 50,
                    "Pretoria": 50,
                },
                "other_count": 0,
            },
        },
    }

    baseline_path = model_directory / "drift_baseline.json"
    baseline_path.write_text(
        json.dumps(baseline),
        encoding="utf-8",
    )

    connection = deployments.get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO model_deployments (
                deployment_id,
                deployment_name,
                model_name,
                model_version,
                alias,
                status,
                error_message,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                deployment_id,
                "Test Drift Deployment",
                model_name,
                model_version,
                None,
                "ACTIVE",
                None,
                "2026-12-21T10:00:00+00:00",
                "2026-12-21T10:00:00+00:00",
            ),
        )
        connection.commit()
    finally:
        connection.close()

    monkeypatch.setattr(
        tracking,
        "get_model_version_details",
        lambda name, version: {
            "run_id": run_id,
        },
    )

    monkeypatch.setattr(
        tracking,
        "get_training_run_details",
        lambda requested_run_id: {
            "run_id": requested_run_id,
            "tags": {"model_id": model_id},
        },
    )

    return {
        "deployment_id": deployment_id,
        "model_id": model_id,
        "model_name": model_name,
        "model_version": model_version,
        "baseline": baseline,
        "baseline_path": baseline_path,
    }


def create_drift_prediction(
    deployment_id,
    input_records,
    *,
    status="SUCCEEDED",
):
    record = history.create_prediction_record(
        deployment_id=deployment_id,
        model_name="Test-Drift-Model",
        model_version="1",
        input_records=input_records,
    )

    if status != "PENDING":
        history.update_prediction_record(
            record["prediction_id"],
            status=status,
            predictions=(
                ["prediction"] if status == "SUCCEEDED" else None
            ),
            execution_time_ms=12.5,
            error_message=(
                "Test prediction failure"
                if status == "FAILED"
                else None
            ),
        )

    return record

def test_load_production_records_includes_succeeded_and_failed(
    drift_environment,
):
    deployment_id = drift_environment["deployment_id"]

    create_drift_prediction(
        deployment_id,
        [{"age": 30, "city": "Johannesburg"}],
        status="SUCCEEDED",
    )
    create_drift_prediction(
        deployment_id,
        [{"age": 40, "city": "Pretoria"}],
        status="FAILED",
    )
    create_drift_prediction(
        deployment_id,
        [{"age": 50, "city": "Johannesburg"}],
        status="PENDING",
    )

    records, request_count = drift._load_production_records(
        deployment_id,
    )

    assert request_count == 2
    assert len(records) == 2
    assert {record["age"] for record in records} == {30, 40}


def test_load_production_records_counts_multiple_observations_per_request(
    drift_environment,
):
    deployment_id = drift_environment["deployment_id"]

    create_drift_prediction(
        deployment_id,
        [
            {"age": 30, "city": "Johannesburg"},
            {"age": 40, "city": "Pretoria"},
            {"age": 50, "city": "Johannesburg"},
        ],
    )

    records, request_count = drift._load_production_records(
        deployment_id,
    )

    assert request_count == 1
    assert len(records) == 3


def test_load_production_records_filters_by_deployment(
    drift_environment,
):
    deployment_id = drift_environment["deployment_id"]

    create_drift_prediction(
        deployment_id,
        [{"age": 30, "city": "Johannesburg"}],
    )
    create_drift_prediction(
        "another-deployment",
        [{"age": 40, "city": "Pretoria"}],
    )

    records, request_count = drift._load_production_records(
        deployment_id,
    )

    assert request_count == 1
    assert len(records) == 1
    assert records[0]["age"] == 30


@pytest.mark.parametrize("limit", [0, -1, 10001, True, 1.5, "10"])
def test_load_production_records_rejects_invalid_limit(
    drift_environment,
    limit,
):
    with pytest.raises(ValueError, match="Limit must be between 1 and 10000"):
        drift._load_production_records(
            drift_environment["deployment_id"],
            limit=limit,
        )


def test_load_production_records_rejects_empty_deployment_id(
    drift_environment,
):
    with pytest.raises(ValueError, match="Deployment ID must be a non-empty string"):
        drift._load_production_records(" ")


def test_load_production_records_applies_time_filters(
    drift_environment,
):
    deployment_id = drift_environment["deployment_id"]

    first = create_drift_prediction(
        deployment_id,
        [{"age": 30, "city": "Johannesburg"}],
    )
    second = create_drift_prediction(
        deployment_id,
        [{"age": 40, "city": "Pretoria"}],
    )

    records, request_count = drift._load_production_records(
        deployment_id,
        start_time=second["created_at"],
        end_time=second["created_at"],
    )

    assert request_count == 1
    assert len(records) == 1
    assert records[0]["age"] == 40

def test_detect_data_drift_returns_complete_report(drift_environment):
    deployment_id = drift_environment["deployment_id"]

    create_drift_prediction(
        deployment_id,
        [
            {"age": 30, "city": "Johannesburg"},
            {"age": 70, "city": "Pretoria"},
        ],
    )

    result = drift.detect_data_drift(deployment_id)

    assert result["deployment_id"] == deployment_id
    assert result["deployment_name"] == "Test Drift Deployment"
    assert result["model_name"] == "Test-Drift-Model"
    assert result["model_version"] == "1"

    assert result["baseline"]["schema_version"] == 1
    assert result["baseline"]["model_id"] == drift_environment["model_id"]
    assert result["baseline"]["training_rows"] == 100
    assert result["baseline"]["feature_count"] == 2

    assert result["production_data"]["prediction_request_count"] == 1
    assert result["production_data"]["observation_count"] == 2
    assert result["production_data"]["feature_count"] == 2
    assert result["sample_confidence"] == {
        "observation_count": 2,
        "minimum_observations": 30,
        "status": "INSUFFICIENT_SAMPLE",
    }
    assert result["production_data"]["unseen_feature_count"] == 0

    assert result["features"]["age"]["feature_type"] == "numeric"
    assert result["features"]["city"]["feature_type"] == "categorical"
    assert result["overall_drift_level"] == "LOW"

    assert result["unseen_features"] == []


def test_detect_data_drift_identifies_unseen_features(drift_environment):
    deployment_id = drift_environment["deployment_id"]

    create_drift_prediction(
        deployment_id,
        [
            {
                "age": 30,
                "city": "Johannesburg",
                "new_feature": "unexpected",
            }
        ],
    )

    result = drift.detect_data_drift(deployment_id)

    assert result["unseen_features"] == ["new_feature"]
    assert result["production_data"]["unseen_feature_count"] == 1
    assert result["features"]["new_feature"]["status"] == "UNSEEN_FEATURE"
    assert result["features"]["new_feature"]["drift_level"] == "SIGNIFICANT"
    assert result["overall_drift_level"] == "SIGNIFICANT"
    assert result["sample_confidence"]["observation_count"] == 1
    assert result["sample_confidence"]["status"] == "INSUFFICIENT_SAMPLE"


def test_detect_data_drift_reports_no_production_data(drift_environment):
    result = drift.detect_data_drift(
        drift_environment["deployment_id"],
    )

    assert result["production_data"]["prediction_request_count"] == 0
    assert result["production_data"]["observation_count"] == 0
    assert result["sample_confidence"]["observation_count"] == 0
    assert result["sample_confidence"]["status"] == "INSUFFICIENT_SAMPLE"
    assert result["overall_drift_level"] == "NO_PRODUCTION_DATA"


def test_detect_data_drift_marks_thirty_observations_as_sufficient(
    drift_environment,
):
    deployment_id = drift_environment["deployment_id"]

    records = [
        {
            "age": 20 + index,
            "city": "Johannesburg" if index % 2 == 0 else "Pretoria",
        }
        for index in range(30)
    ]

    create_drift_prediction(deployment_id, records)

    result = drift.detect_data_drift(deployment_id)

    assert result["production_data"]["observation_count"] == 30
    assert result["sample_confidence"] == {
        "observation_count": 30,
        "minimum_observations": 30,
        "status": "SUFFICIENT_SAMPLE",
    }


def test_detect_data_drift_rejects_missing_deployment(drift_environment):
    with pytest.raises(ValueError, match="Deployment not found"):
        drift._load_drift_baseline("missing-deployment")


def test_detect_data_drift_rejects_missing_baseline(drift_environment):
    drift_environment["baseline_path"].unlink()

    with pytest.raises(ValueError, match="Drift baseline is unavailable"):
        drift._load_drift_baseline(
            drift_environment["deployment_id"],
        )


def test_detect_data_drift_rejects_invalid_model_id(
    drift_environment,
    monkeypatch,
):
    monkeypatch.setattr(
        tracking,
        "get_training_run_details",
        lambda run_id: {
            "run_id": run_id,
            "tags": {"model_id": "not-a-valid-uuid"},
        },
    )

    with pytest.raises(ValueError, match="invalid model ID"):
        drift._load_drift_baseline(
            drift_environment["deployment_id"],
        )


@pytest.mark.parametrize("limit", [0, -1, 10001, True, 1.5, "10"])
def test_detect_data_drift_rejects_invalid_limit(
    drift_environment,
    limit,
):
    with pytest.raises(ValueError, match="Limit must be between 1 and 10000"):
        drift.detect_data_drift(
            drift_environment["deployment_id"],
            limit=limit,
        )

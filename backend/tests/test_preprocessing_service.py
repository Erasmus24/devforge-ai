
import uuid

import pandas as pd
import pytest

from app.models.preprocessing import PreprocessingRequest
from app.services.dataset_service import DatasetError
from app.services import preprocessing_service


@pytest.fixture
def preprocessing_environment(tmp_path, monkeypatch):
    """
    Isolate preprocessing tests from real dataset storage.
    """

    dataset_id = str(uuid.uuid4())

    dataframe = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 6],
        "age": [25, 32, 45, 29, 38, 32],
        "income": [35000, 52000, 78000, None, 61000, 52000],
        "churn": [0, 1, 0, 1, 0, 1],
    })

    monkeypatch.setattr(
        preprocessing_service,
        "PROCESSED_STORAGE",
        tmp_path / "processed",
    )

    monkeypatch.setattr(
        preprocessing_service,
        "_read_dataframe",
        lambda requested_id: dataframe.copy(),
    )

    return dataset_id, dataframe


def make_request(dataset_id, operation, **kwargs):
    return PreprocessingRequest(
        dataset_id=dataset_id,
        operation=operation,
        **kwargs,
    )


def test_handle_missing_values_with_median(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "handle_missing",
        columns=["income"],
        strategy="median",
    )

    result = preprocessing_service.preprocess_dataset(request)

    assert result["profile"]["row_count"] == 6
    assert result["profile"]["column_count"] == 4

    income = [
        row["income"]
        for row in result["preview"]["rows"]
    ]

    assert income[3] == 52000
    assert result["dataset_id"] != dataset_id


def test_remove_duplicate_rows(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "remove_duplicates",
        columns=["age", "income", "churn"],
    )

    result = preprocessing_service.preprocess_dataset(request)

    assert result["profile"]["row_count"] == 5
    assert "1 rows removed" in result["message"]


def test_one_hot_encoding_without_missing_values(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "encode_features",
        columns=["churn"],
        strategy="one_hot",
    )

    result = preprocessing_service.preprocess_dataset(request)

    columns = result["preview"]["columns"]

    assert "churn" not in columns
    assert "churn_0" in columns
    assert "churn_1" in columns
    assert "churn_nan" not in columns

    assert result["profile"]["row_count"] == 6


def test_one_hot_encoding_with_missing_values(
    preprocessing_environment,
):
    dataset_id, dataframe = preprocessing_environment

    dataframe["churn"] = [0, 1, None, 1, 0, 1]

    request = make_request(
        dataset_id,
        "encode_features",
        columns=["churn"],
        strategy="one_hot",
    )

    result = preprocessing_service.preprocess_dataset(request)

    columns = result["preview"]["columns"]

    assert "churn_nan" in columns
    assert "churn_0.0" in columns
    assert "churn_1.0" in columns


def test_label_encoding(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "encode_features",
        columns=["churn"],
        strategy="label",
    )

    result = preprocessing_service.preprocess_dataset(request)

    assert "churn" in result["preview"]["columns"]

    encoded_values = {
        row["churn"]
        for row in result["preview"]["rows"]
    }

    assert encoded_values == {0, 1}


def test_standard_scaling(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "scale_features",
        columns=["age", "income"],
        strategy="standard",
    )

    # Handle missing income before scaling.
    imputation = preprocessing_service.preprocess_dataset(
        make_request(
            dataset_id,
            "handle_missing",
            columns=["income"],
            strategy="median",
        )
    )

    request.dataset_id = imputation["dataset_id"]

    result = preprocessing_service.preprocess_dataset(request)

    rows = result["preview"]["rows"]

    age_values = [row["age"] for row in rows]
    income_values = [row["income"] for row in rows]

    assert sum(age_values) / len(age_values) == pytest.approx(0, abs=1e-10)
    assert sum(income_values) / len(income_values) == pytest.approx(0, abs=1e-10)


def test_minmax_scaling(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    imputation = preprocessing_service.preprocess_dataset(
        make_request(
            dataset_id,
            "handle_missing",
            columns=["income"],
            strategy="median",
        )
    )

    request = make_request(
        imputation["dataset_id"],
        "scale_features",
        columns=["age", "income"],
        strategy="minmax",
    )

    result = preprocessing_service.preprocess_dataset(request)

    rows = result["preview"]["rows"]

    for column in ["age", "income"]:
        values = [row[column] for row in rows]

        assert min(values) == pytest.approx(0)
        assert max(values) == pytest.approx(1)


def test_train_test_split_persists_both_datasets(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "train_test_split",
        test_size=0.2,
        random_state=42,
    )

    result = preprocessing_service.preprocess_dataset(request)

    assert result.train_rows == 4
    assert result.test_rows == 2

    assert result.train_dataset_id != result.test_dataset_id
    assert result.train_dataset_id != dataset_id
    assert result.test_dataset_id != dataset_id

    train_directory = (
        preprocessing_service.PROCESSED_STORAGE
        / result.train_dataset_id
    )

    test_directory = (
        preprocessing_service.PROCESSED_STORAGE
        / result.test_dataset_id
    )

    assert (train_directory / "dataset.csv").exists()
    assert (train_directory / "metadata.json").exists()

    assert (test_directory / "dataset.csv").exists()
    assert (test_directory / "metadata.json").exists()


def test_invalid_dataset_id_raises_error():
    request = make_request(
        "invalid-id",
        "remove_duplicates",
    )

    with pytest.raises(DatasetError, match="Invalid dataset ID"):
        preprocessing_service.preprocess_dataset(request)


def test_unknown_column_raises_error(
    preprocessing_environment,
):
    dataset_id, _ = preprocessing_environment

    request = make_request(
        dataset_id,
        "remove_duplicates",
        columns=["unknown_column"],
    )

    with pytest.raises(DatasetError, match="Unknown columns"):
        preprocessing_service.preprocess_dataset(request)


def test_mean_imputation_rejects_text_columns(
    preprocessing_environment,
):
    dataset_id, dataframe = preprocessing_environment

    dataframe["customer_type"] = [
        "new",
        "existing",
        "new",
        "existing",
        "new",
        "existing",
    ]

    dataframe.loc[0, "customer_type"] = None

    request = make_request(
        dataset_id,
        "handle_missing",
        columns=["customer_type"],
        strategy="mean",
    )

    with pytest.raises(DatasetError, match="must be numeric"):
        preprocessing_service.preprocess_dataset(request)


def test_empty_result_is_rejected(
    preprocessing_environment,
):
    dataset_id, dataframe = preprocessing_environment

    dataframe["income"] = None

    request = make_request(
        dataset_id,
        "handle_missing",
        columns=["income"],
        strategy="drop_rows",
    )

    with pytest.raises(DatasetError, match="empty dataset"):
        preprocessing_service.preprocess_dataset(request)

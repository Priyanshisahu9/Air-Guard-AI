"""Tests for AirGuard AI single-record and batch prediction."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from airguard_ai.config import MODEL_DIR, PROCESSED_DATA_DIR
from airguard_ai.data.features import TARGET_COLUMN
from airguard_ai.prediction.predict import load_model, predict, predict_csv


MODEL_PATH = MODEL_DIR / "airguard_random_forest_pipeline.joblib"
SAMPLE_PATH = PROCESSED_DATA_DIR / "prediction_sample.json"
FEATURES_PATH = PROCESSED_DATA_DIR / "features.csv"


@pytest.fixture(scope="module")
def fitted_model() -> Any:
    """Load the actual trained pipeline once for prediction tests."""
    return load_model(MODEL_PATH)


@pytest.fixture
def real_sample() -> dict[str, Any]:
    """Load the checked sample generated from an actual raw data row."""
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def test_model_loads_from_configured_artifact(fitted_model: Any) -> None:
    assert MODEL_PATH.is_file()
    assert callable(fitted_model.predict)
    assert list(fitted_model.feature_names_in_) == [
        "year",
        "month",
        "day",
        "PM2.5",
        "PM10",
        "NO",
        "NO2",
        "NOx",
        "NH3",
        "CO",
        "SO2",
        "O3",
        "Benzene",
        "City",
    ]


def test_valid_sample_returns_prediction_and_probabilities(
    fitted_model: Any,
    real_sample: dict[str, Any],
) -> None:
    result = predict(real_sample, model=fitted_model)
    json_result = predict(json.dumps(real_sample), model=fitted_model)

    assert result["predicted_class"] in fitted_model.named_steps["classifier"].classes_
    assert 0.0 <= result["prediction_probability"] <= 1.0
    assert sum(result["class_probabilities"].values()) == pytest.approx(1.0)
    assert json_result == result


def test_missing_or_unexpected_feature_is_rejected(
    fitted_model: Any,
    real_sample: dict[str, Any],
) -> None:
    missing_feature = dict(real_sample)
    missing_feature.pop("PM10")
    with pytest.raises(ValueError, match="missing feature"):
        predict(missing_feature, model=fitted_model)

    extra_feature = {**real_sample, TARGET_COLUMN: "Good"}
    with pytest.raises(ValueError, match="unexpected column"):
        predict(extra_feature, model=fitted_model)


def test_pipeline_handles_missing_values(
    fitted_model: Any,
    real_sample: dict[str, Any],
) -> None:
    sample_with_missing_values = dict(real_sample)
    sample_with_missing_values["PM10"] = None
    sample_with_missing_values["City"] = None

    result = predict(sample_with_missing_values, model=fitted_model)

    assert result["predicted_class"] in fitted_model.named_steps["classifier"].classes_


def test_invalid_numeric_input_has_clear_error(
    fitted_model: Any,
    real_sample: dict[str, Any],
) -> None:
    invalid_sample = dict(real_sample)
    invalid_sample["PM2.5"] = "not-a-number"

    with pytest.raises(ValueError, match="must contain numbers or nulls"):
        predict(invalid_sample, model=fitted_model)


def test_batch_csv_predictions_are_saved(
    fitted_model: Any,
    tmp_path: Path,
) -> None:
    source = pd.read_csv(FEATURES_PATH, nrows=3).drop(columns=[TARGET_COLUMN])
    input_path = tmp_path / "prediction_input.csv"
    output_path = tmp_path / "prediction_output.csv"
    source.to_csv(input_path, index=False)

    results = predict_csv(input_path, output_path, model=fitted_model)

    assert len(results) == 3
    assert {"predicted_class", "prediction_probability"}.issubset(results.columns)
    assert output_path.is_file()
    assert len(pd.read_csv(output_path)) == 3


def test_missing_model_path_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Trained model artifact not found"):
        load_model(tmp_path / "missing.joblib")

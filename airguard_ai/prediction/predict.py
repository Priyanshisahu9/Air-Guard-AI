"""Prediction helpers and CLI for the saved AirGuard AI classifier."""

import argparse
import json
import logging
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from airguard_ai.config import MODEL_DIR


LOGGER = logging.getLogger(__name__)

MODEL_PATH = MODEL_DIR / "airguard_random_forest_pipeline.joblib"
NUMERIC_TRANSFORMER_NAME = "numeric"
CATEGORICAL_TRANSFORMER_NAME = "categorical"


def load_model(model_path: str | Path = MODEL_PATH) -> Any:
    """Load the fitted preprocessing and classifier pipeline from joblib.

    Args:
        model_path: Path to the serialized fitted pipeline.

    Returns:
        The loaded pipeline.

    Raises:
        FileNotFoundError: If the model artifact does not exist.
        RuntimeError: If the artifact is invalid or does not expose the fitted
            pipeline's prediction and feature-schema interfaces.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model artifact not found: {path}")

    try:
        model = joblib.load(path)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
        TypeError,
        ValueError,
    ) as error:
        raise RuntimeError(f"Could not load trained model from '{path}'.") from error

    if not callable(getattr(model, "predict", None)):
        raise RuntimeError(f"Model artifact at '{path}' does not support prediction.")
    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError(
            f"Model artifact at '{path}' does not expose its trained feature names."
        )

    LOGGER.info("Loaded model artifact from %s.", path)
    return model


def _read_sample_json(value: str) -> Mapping[str, Any]:
    """Read one JSON object from an inline string or a JSON file."""
    stripped = value.strip()
    if stripped.startswith("{"):
        try:
            sample = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON input: {error.msg}.") from error
    else:
        path = Path(stripped)
        if not path.is_file():
            raise FileNotFoundError(
                f"JSON input must be an object or an existing file: {path}"
            )
        try:
            sample = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in '{path}': {error.msg}.") from error

    if not isinstance(sample, Mapping):
        raise ValueError("JSON prediction input must be one object.")
    return sample


def _as_frame(data: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    """Convert one mapping or a batch DataFrame to a checked frame."""
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, Mapping):
        frame = pd.DataFrame([data])
    else:
        raise TypeError("Prediction input must be a feature dictionary or DataFrame.")

    if frame.empty:
        raise ValueError("Prediction input must contain at least one record.")
    if frame.columns.duplicated().any():
        raise ValueError("Prediction input contains duplicate feature names.")
    return frame


def _prepare_features(
    data: pd.DataFrame | Mapping[str, Any],
    model: Any,
) -> pd.DataFrame:
    """Validate feature names and values against the fitted model pipeline."""
    frame = _as_frame(data)
    expected_columns = list(model.feature_names_in_)
    missing_columns = [column for column in expected_columns if column not in frame]
    extra_columns = [column for column in frame.columns if column not in expected_columns]

    if missing_columns or extra_columns:
        details = []
        if missing_columns:
            details.append(f"missing feature(s): {missing_columns}")
        if extra_columns:
            details.append(f"unexpected column(s): {extra_columns}")
        raise ValueError(
            "Input columns do not match the trained model schema: "
            + "; ".join(details)
        )

    # Reorder data to the saved pipeline's exact feature order. Missing values
    # remain missing for the pipeline's already-fitted imputers.
    frame = frame.loc[:, expected_columns].copy()
    preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
    if preprocessor is None:
        return frame

    for name, _, columns in preprocessor.transformers_:
        if name == NUMERIC_TRANSFORMER_NAME:
            for column in columns:
                values = pd.to_numeric(frame[column], errors="coerce")
                invalid = frame[column].notna() & values.isna()
                if invalid.any():
                    raise ValueError(
                        f"Numeric feature '{column}' must contain numbers or nulls."
                    )
                finite_values = values.dropna().astype(float)
                if not np.isfinite(finite_values).all():
                    raise ValueError(
                        f"Numeric feature '{column}' must contain finite values or nulls."
                    )
                frame[column] = values
        elif name == CATEGORICAL_TRANSFORMER_NAME:
            for column in columns:
                invalid = frame[column].dropna().map(
                    lambda value: not isinstance(value, str)
                )
                if invalid.any():
                    raise ValueError(
                        f"Categorical feature '{column}' must contain text or nulls."
                    )

    return frame


def _predict_frame(frame: pd.DataFrame, model: Any) -> pd.DataFrame:
    """Generate predictions and probabilities for validated feature rows."""
    try:
        predictions = np.asarray(model.predict(frame)).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Model prediction failed: {error}") from error

    if len(predictions) != len(frame):
        raise ValueError("Model returned a different number of predictions than inputs.")

    results = pd.DataFrame({"predicted_class": predictions}, index=frame.index)
    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        return results

    try:
        probabilities = np.asarray(predict_proba(frame))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Model probability prediction failed: {error}") from error

    classifier = getattr(model, "named_steps", {}).get("classifier")
    classes = getattr(model, "classes_", None)
    if classes is None:
        classes = getattr(classifier, "classes_", None)
    if (
        probabilities.ndim != 2
        or probabilities.shape[0] != len(frame)
        or classes is None
        or probabilities.shape[1] != len(classes)
    ):
        raise ValueError("Model returned probabilities with an invalid shape.")

    class_indices = {label: index for index, label in enumerate(classes)}
    try:
        predicted_indices = [class_indices[label] for label in predictions]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "Predicted class is not present in the model's probability classes."
        ) from error

    results["prediction_probability"] = probabilities[
        np.arange(len(frame)), predicted_indices
    ]
    for index, label in enumerate(classes):
        results[f"probability_{label}"] = probabilities[:, index]
    return results


def predict(
    sample: Mapping[str, Any] | str,
    model: Any | None = None,
) -> dict[str, Any]:
    """Predict one record from a dictionary or JSON object.

    Args:
        sample: Record containing exactly the fitted model's feature columns,
            or a JSON object string with those same columns.
        model: Optional previously loaded pipeline. The default loads the
            configured joblib artifact.

    Returns:
        Predicted class, predicted-class probability, and class probabilities
        when the estimator supports ``predict_proba``.

    Raises:
        FileNotFoundError: If the configured model artifact is missing.
        TypeError: If the input is not a dictionary or JSON object.
        ValueError: If input names or values do not match the model schema.
        RuntimeError: If the model artifact cannot be loaded.
    """
    fitted_model = model if model is not None else load_model()
    mapping = _read_sample_json(sample) if isinstance(sample, str) else sample
    frame = _prepare_features(mapping, fitted_model)
    output = _predict_frame(frame, fitted_model).iloc[0]

    result: dict[str, Any] = {"predicted_class": output["predicted_class"]}
    if "prediction_probability" in output:
        result["prediction_probability"] = float(output["prediction_probability"])
        result["class_probabilities"] = {
            str(column.removeprefix("probability_")): float(output[column])
            for column in output.index
            if column.startswith("probability_")
        }
    return result


def predict_csv(
    csv_path: str | Path,
    output_path: str | Path | None = None,
    model: Any | None = None,
) -> pd.DataFrame:
    """Predict a batch CSV using the saved pipeline and optionally save results.

    The input CSV must contain exactly the model feature columns; target or
    other extra columns are rejected. The returned CSV includes input features,
    predicted class, and probability columns when available.

    Args:
        csv_path: Input CSV containing model feature columns.
        output_path: Optional destination for predictions.
        model: Optional previously loaded pipeline.

    Returns:
        Input rows joined with their predictions and class probabilities.
    """
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {source}")
    destination = Path(output_path) if output_path is not None else None
    if destination is not None and destination.resolve() == source.resolve():
        raise ValueError("Output path must not overwrite the prediction input CSV.")

    try:
        input_frame = pd.read_csv(source)
    except (OSError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read prediction CSV '{source}': {error}") from error

    fitted_model = model if model is not None else load_model()
    features = _prepare_features(input_frame, fitted_model)
    output = pd.concat(
        [
            features.reset_index(drop=True),
            _predict_frame(features, fitted_model).reset_index(drop=True),
        ],
        axis=1,
    )

    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(destination, index=False)
        LOGGER.info("Saved predictions to %s.", destination)
    return output


def main() -> None:
    """Run single-record JSON or batch CSV predictions from the command line."""
    parser = argparse.ArgumentParser(
        description="Predict AQI_Bucket using the saved AirGuard AI pipeline."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--json",
        dest="json_input",
        help="One JSON object, or a path to a JSON file containing that object.",
    )
    input_group.add_argument(
        "--csv",
        dest="csv_input",
        type=Path,
        help="CSV file with exactly the trained model feature columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output CSV path (only valid with --csv).",
    )
    arguments = parser.parse_args()

    if arguments.output is not None and arguments.csv_input is None:
        parser.error("--output can only be used with --csv.")

    try:
        if arguments.json_input is not None:
            result = predict(arguments.json_input)
            print(json.dumps(result, indent=2))
            return

        results = predict_csv(arguments.csv_input, arguments.output)
        if arguments.output is None:
            print(results.to_string(index=False))
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()

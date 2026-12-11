"""Train, evaluate, and save the AirGuard AI classification pipeline."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from airguard_ai.config import MODEL_DIR, PROJECT_ROOT, PROCESSED_DATA_DIR, REPORT_DIR
from airguard_ai.data.features import DATE_FEATURES, POLLUTANT_FEATURES
from airguard_ai.evaluation.evaluate import evaluate_model


LOGGER = logging.getLogger(__name__)

TARGET_COLUMN = "AQI_Bucket"
FEATURES_PATH = PROCESSED_DATA_DIR / "features.csv"
MODEL_PATH = MODEL_DIR / "airguard_random_forest_pipeline.joblib"
METRICS_PATH = REPORT_DIR / "training_metrics.json"
MLFLOW_TRACKING_DATABASE = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_TRACKING_DATABASE.as_posix()}"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CITY_FEATURES = ("City",)
ALLOWED_FEATURES = (*DATE_FEATURES, *POLLUTANT_FEATURES, *CITY_FEATURES)


def load_training_data(file_path: str | Path = FEATURES_PATH) -> pd.DataFrame:
    """Load the prepared feature dataset.

    Args:
        file_path: Path to the prepared CSV file.

    Returns:
        The loaded dataset.

    Raises:
        FileNotFoundError: If the input CSV does not exist.
        pd.errors.ParserError: If pandas cannot parse the CSV.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prepared feature dataset not found: {path}")
    return pd.read_csv(path)


def separate_features_and_target(
    data: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate allowed input features from the target without leakage.

    Only feature columns produced by ``airguard_ai.data.features`` are used.
    This whitelist excludes AQI and any unrecognized or target-derived
    columns, while the target column itself is returned separately.

    Args:
        data: Prepared feature dataset.
        target_column: Name of the classification target.

    Returns:
        A tuple of model inputs and target labels.

    Raises:
        TypeError: If data is not a pandas DataFrame.
        ValueError: If the target is missing, incomplete, or no features exist.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if target_column not in data.columns:
        raise ValueError(f"Required target column '{target_column}' is missing.")
    if data[target_column].isna().any():
        raise ValueError(
            f"Target column '{target_column}' contains missing labels; "
            "remove or correct them before training."
        )

    # Use only features emitted by feature engineering; unknown columns could
    # contain AQI or other information derived from the target.
    feature_columns = [
        column
        for column in ALLOWED_FEATURES
        if column in data.columns and column not in {target_column, "AQI"}
    ]
    if not feature_columns:
        raise ValueError("No supported, non-leaking input features were found.")

    features = data.loc[:, feature_columns].copy()
    target = data[target_column].copy()
    if target.nunique() < 2:
        raise ValueError("At least two target classes are required for classification.")

    excluded_columns = [
        column
        for column in data.columns
        if column != target_column and column not in feature_columns
    ]
    LOGGER.info("Using input features: %s", feature_columns)
    LOGGER.info("Excluded unsupported or target-derived columns: %s", excluded_columns)
    return features, target


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create separate training and test sets, stratifying when feasible.

    Args:
        features: Model input features.
        target: Target labels corresponding to the feature rows.
        test_size: Fraction of data reserved for testing.
        random_state: Seed used for a reproducible split.

    Returns:
        Training features, test features, training labels, and test labels.

    Raises:
        ValueError: If the split size or input row counts are invalid.
    """
    if len(features) != len(target):
        raise ValueError("features and target must contain the same number of rows.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    # Stratification is safe only when each class can appear in both splits.
    class_counts = target.value_counts()
    test_count = int(len(target) * test_size + 0.999999)
    train_count = len(target) - test_count
    stratify_target = None
    can_stratify = (
        len(class_counts) > 1
        and class_counts.min() >= 2
        and len(class_counts) <= min(test_count, train_count)
    )
    if can_stratify:
        stratify_target = target
    else:
        LOGGER.warning(
            "Stratified split is not feasible for this target distribution; "
            "using a reproducible random split."
        )

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )


def build_training_pipeline(features: pd.DataFrame) -> Pipeline:
    """Build preprocessing and Random Forest steps as one sklearn pipeline.

    Imputers and the categorical encoder are fitted later, when the pipeline
    is trained on the training split only.

    Args:
        features: Training feature frame used to identify column types.

    Returns:
        An unfitted preprocessing and classifier pipeline.

    Raises:
        ValueError: If there are no features to process.
    """
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    if not numeric_columns and not categorical_columns:
        raise ValueError("No input features are available to build the pipeline.")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median"))]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", classifier)]
    )


def save_pipeline(pipeline: Pipeline, file_path: str | Path = MODEL_PATH) -> Path:
    """Persist the complete fitted preprocessing and model pipeline with joblib."""
    destination = Path(file_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    LOGGER.info("Saved fitted pipeline to %s", destination)
    return destination


def save_metrics(
    metrics: dict[str, Any],
    file_path: str | Path = METRICS_PATH,
) -> Path:
    """Save evaluation metrics and the classification report as JSON."""
    destination = Path(file_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    LOGGER.info("Saved evaluation metrics to %s", destination)
    return destination


def log_experiment(
    pipeline,
    metrics: dict[str, Any],
    metrics_path: str | Path,
    training_rows: int,
    test_rows: int,
    feature_columns: list[str],
) -> None:
    """Log the run parameters, metrics, and report artifact to MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("AirGuard AI Classification")
    with mlflow.start_run():
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            registered_model_name="AirGuard-AI-Classification",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )
        mlflow.log_params(
            {
                "model": "RandomForestClassifier",
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "training_rows": training_rows,
                "test_rows": test_rows,
                "features": ", ".join(feature_columns),
            }
        )
        mlflow.log_metrics(
            {
                metric_name: metrics[metric_name]
                for metric_name in (
                    "accuracy",
                    "precision_weighted",
                    "recall_weighted",
                    "f1_weighted",
                )
            }
        )
        mlflow.log_artifact(str(metrics_path))
    LOGGER.info("Logged training metrics and report to MLflow.")


def train_model(
    data_path: str | Path = FEATURES_PATH,
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> dict[str, Any]:
    """Train, evaluate, log, and save an AirGuard AI model.

    The test partition is kept out of fitting; the full pipeline learns all
    preprocessing statistics from the training partition only.

    Returns:
        Evaluation metrics and the detailed classification report.

    Raises:
        FileNotFoundError: If the prepared features file is missing.
        ValueError: If the dataset is missing its target or usable features.
        OSError: If model or metrics output cannot be saved.
        mlflow.exceptions.MlflowException: If experiment tracking fails.
    """
    data = load_training_data(data_path)
    features, target = separate_features_and_target(data)
    all_labels = target.drop_duplicates().tolist()

    train_features, test_features, train_target, test_target = split_data(
        features, target
    )
    LOGGER.info(
        "Split dataset into %d training rows and %d test rows.",
        len(train_features),
        len(test_features),
    )

    # Fit the whole pipeline on training data only, keeping imputation and
    # one-hot category discovery isolated from the test partition.
    pipeline = build_training_pipeline(train_features)
    pipeline.fit(train_features, train_target)

    # Evaluate only against the untouched held-out test partition.
    metrics = evaluate_model(
        pipeline,
        test_features,
        test_target,
        labels=all_labels,
    )
    model_destination = save_pipeline(pipeline, model_path)
    metrics_destination = save_metrics(metrics, metrics_path)
    log_experiment(
        pipeline=pipeline,
        metrics=metrics,
        metrics_path=metrics_destination,
        training_rows=len(train_features),
        test_rows=len(test_features),
        feature_columns=features.columns.tolist(),
    )

    LOGGER.info("Model artifact ready at %s", model_destination)
    return metrics


def main() -> None:
    """Run the complete model training workflow."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        metrics = train_model()
    except Exception:
        LOGGER.exception("AirGuard AI model training failed.")
        raise

    LOGGER.info(
        "Test metrics — accuracy: %.4f, weighted precision: %.4f, "
        "weighted recall: %.4f, weighted F1: %.4f",
        metrics["accuracy"],
        metrics["precision_weighted"],
        metrics["recall_weighted"],
        metrics["f1_weighted"],
    )


if __name__ == "__main__":
    main()

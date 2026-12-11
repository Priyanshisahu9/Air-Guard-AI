"""Feature preparation utilities for air-pollution prediction."""

from pathlib import Path

import pandas as pd

from airguard_ai.config import PROCESSED_DATA_DIR


INPUT_PATH = PROCESSED_DATA_DIR / "cleaned_city_day.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "features.csv"
TARGET_COLUMN = "AQI_Bucket"
POLLUTANT_FEATURES = (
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
)
DATE_FEATURES = ("year", "month", "day")


def load_cleaned_data(file_path: str | Path = INPUT_PATH) -> pd.DataFrame:
    """Load the cleaned dataset from a CSV file.

    Args:
        file_path: Path to the cleaned dataset.

    Returns:
        The loaded dataset as a DataFrame.

    Raises:
        FileNotFoundError: If the cleaned dataset does not exist.
        pd.errors.ParserError: If the CSV cannot be parsed.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")
    return pd.read_csv(path)


def build_features(
    data: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Create model features and separate them from the target.

    Available pollutant columns and City are retained. If Date is available,
    year, month, and day are extracted; missing date values remain missing for
    preprocessing during model training. AQI is never included as a feature.

    Args:
        data: Cleaned dataset.
        target_column: Name of the target column.

    Returns:
        A tuple containing the feature DataFrame and target Series.

    Raises:
        TypeError: If data is not a pandas DataFrame.
        ValueError: If the target column is missing or no features are available.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if target_column not in data.columns:
        raise ValueError(f"Required target column '{target_column}' is missing.")

    prepared = data.copy()
    selected_date_features: list[str] = []
    if "Date" in prepared.columns:
        dates = pd.to_datetime(prepared["Date"], errors="coerce")
        prepared["year"] = dates.dt.year
        prepared["month"] = dates.dt.month
        prepared["day"] = dates.dt.day
        selected_date_features.extend(DATE_FEATURES)

    selected_pollutants = [
        column for column in POLLUTANT_FEATURES if column in prepared.columns
    ]
    selected_features = (
        selected_date_features
        + selected_pollutants
        + (["City"] if "City" in prepared.columns else [])
    )

    missing_features = [
        column
        for column in POLLUTANT_FEATURES
        if column not in prepared.columns
    ]
    if missing_features:
        print(f"Warning: pollutant columns not found and skipped: {missing_features}")
    if "Date" not in prepared.columns:
        print("Warning: Date column not found; year, month, and day were skipped.")
    if "City" not in prepared.columns:
        print("Warning: City column not found; it was skipped.")
    if not selected_features:
        raise ValueError("No supported feature columns are available in the dataset.")

    features = prepared.loc[:, selected_features].copy()
    target = prepared[target_column].copy()
    return features, target


def save_features_and_target(
    features: pd.DataFrame,
    target: pd.Series,
    output_path: str | Path = OUTPUT_PATH,
    target_column: str = TARGET_COLUMN,
) -> Path:
    """Save features and target together as a CSV without writing the index.

    Args:
        features: Prepared model features.
        target: Target values corresponding row-for-row with features.
        output_path: Destination CSV path.
        target_column: Column name to use for the target in the output.

    Returns:
        The path to the saved CSV file.

    Raises:
        ValueError: If features and target have different row counts.
        OSError: If the output directory or CSV cannot be written.
    """
    if len(features) != len(target):
        raise ValueError("features and target must contain the same number of rows.")

    output = features.copy()
    output[target_column] = target.to_numpy()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return destination


def main() -> None:
    """Load, prepare, report, and save the cleaned dataset's features."""
    data = load_cleaned_data()
    features, target = build_features(data)

    print(f"Selected features: {features.columns.tolist()}")
    print(f"Feature shape: {features.shape}")
    print(f"Target shape: {target.shape}")

    saved_path = save_features_and_target(features, target)
    print(f"Prepared features and target saved to: {saved_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, OSError, TypeError, ValueError, pd.errors.ParserError) as error:
        print(f"Error preparing features: {error}")

"""Cleaning utilities for the AirGuard AI air-quality dataset."""

from pathlib import Path

import pandas as pd

from airguard_ai.config import PROCESSED_DATA_DIR
from airguard_ai.data.data_loader import load_data


DEFAULT_OUTPUT_PATH = PROCESSED_DATA_DIR / "cleaned_city_day.csv"
REQUIRED_COLUMNS = {"Date", "AQI_Bucket"}


def clean_data(
    data: pd.DataFrame | None = None,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Clean the air-quality dataset and save a processed copy.

    The original CSV is never changed. Missing numerical values are left
    untouched so that an imputer can be fitted only on training data inside
    the model-training pipeline, preventing data leakage.

    Args:
        data: Optional DataFrame to clean. If omitted, ``load_data`` loads
            ``data/raw/city_day.csv``.
        output_path: Destination for the cleaned CSV.

    Returns:
        The cleaned DataFrame.

    Raises:
        ValueError: If required columns are missing or ``data`` is invalid.
        OSError: If the cleaned dataset cannot be saved.
    """
    if data is None:
        data = load_data()
    elif not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a pandas DataFrame or None.")

    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    records_before = len(data)
    cleaned = data.copy()
    cleaned = cleaned.drop_duplicates()

    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["Date", "AQI_Bucket"])
    cleaned = cleaned.reset_index(drop=True)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(destination, index=False)

    print(f"Records before cleaning: {records_before}")
    print(f"Records after cleaning: {len(cleaned)}")
    print("\nRemaining missing values:")
    print(cleaned.isna().sum())

    return cleaned


if __name__ == "__main__":
    try:
        clean_data()
    except (FileNotFoundError, OSError, ValueError) as error:
        print(f"Error: {error}")

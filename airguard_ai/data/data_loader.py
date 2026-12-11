"""Utilities for loading and inspecting AirGuard AI datasets."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "city_day.csv"


def load_data(file_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load an air pollution CSV file into a pandas DataFrame.

    Args:
        file_path: Path to the CSV file. Defaults to
            ``data/raw/city_day.csv`` in the project root.

    Returns:
        The loaded dataset.

    Raises:
        FileNotFoundError: If the requested CSV file does not exist.
        ValueError: If the provided path does not point to a CSV file.
    """
    path = Path(file_path)

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file, but received: {path}")

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Place city_day.csv in data/raw/."
        )

    return pd.read_csv(path)


def inspect_data(data: pd.DataFrame) -> None:
    """Display basic quality and summary information for a dataset.

    Args:
        data: Dataset to inspect.
    """
    print(f"Dataset shape: {data.shape}")
    print("\nColumn names:")
    print(list(data.columns))

    print("\nMissing values by column:")
    print(data.isna().sum())

    print(f"\nDuplicate rows: {data.duplicated().sum()}")

    print("\nDescriptive statistics:")
    print(data.describe(include="all"))


if __name__ == "__main__":
    try:
        dataset = load_data()
        inspect_data(dataset)
    except FileNotFoundError as error:
        print(f"Error: {error}")
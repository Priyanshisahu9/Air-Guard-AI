"""Input-data drift monitoring helpers."""

from typing import Any

import pandas as pd


def compare_feature_statistics(
    reference: pd.DataFrame, current: pd.DataFrame
) -> pd.DataFrame:
    """Compare numeric feature means between reference and current data."""
    reference_means = reference.select_dtypes("number").mean().rename("reference_mean")
    current_means = current.select_dtypes("number").mean().rename("current_mean")
    return pd.concat([reference_means, current_means], axis=1)

"""File input/output helpers."""

from pathlib import Path
from typing import Any

import joblib


def save_model(model: Any, path: str | Path) -> None:
    """Persist a fitted model to disk."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def load_model(path: str | Path) -> Any:
    """Load a persisted model from disk."""
    return joblib.load(path)

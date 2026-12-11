"""Monitoring checks for model and pipeline health."""

from typing import Any


def check_model_ready(model: Any) -> bool:
    """Return whether a model exposes a prediction interface."""
    return callable(getattr(model, "predict", None))

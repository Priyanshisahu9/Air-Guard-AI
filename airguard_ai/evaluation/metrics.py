"""Reusable classification and regression metrics."""

from typing import Any, Sequence

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.utils.multiclass import unique_labels


def regression_metrics(actual: Any, predicted: Any) -> dict[str, float]:
    """Calculate standard regression metrics."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
    }


def classification_metrics(
    actual: Any,
    predicted: Any,
    labels: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Calculate weighted classification scores and class-level diagnostics.

    Args:
        actual: Ground-truth labels from the held-out evaluation data.
        predicted: Labels predicted by the fitted model.
        labels: Optional class order shared by the confusion matrix and report.

    Returns:
        Accuracy, weighted precision/recall/F1, confusion matrix and report.
    """
    evaluation_labels = (
        list(labels) if labels is not None else unique_labels(actual, predicted).tolist()
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_weighted": float(
            precision_score(
                actual,
                predicted,
                labels=evaluation_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                actual,
                predicted,
                labels=evaluation_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                actual,
                predicted,
                labels=evaluation_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=evaluation_labels
        ).tolist(),
        "confusion_matrix_labels": [str(label) for label in evaluation_labels],
        "classification_report": classification_report(
            actual,
            predicted,
            labels=evaluation_labels,
            output_dict=True,
            zero_division=0,
        ),
    }

"""Evaluation workflow orchestration."""

from typing import Any, Sequence

from sklearn.metrics import classification_report
from sklearn.utils.multiclass import unique_labels

from airguard_ai.evaluation.metrics import classification_metrics


def evaluate_model(
    model: Any,
    features: Any,
    target: Any,
    labels: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a fitted classifier on held-out features and labels."""
    predictions = model.predict(features)
    evaluation_labels = (
        list(labels) if labels is not None else unique_labels(target, predictions).tolist()
    )
    metrics = classification_metrics(target, predictions, evaluation_labels)

    print("Classification report:")
    print(
        classification_report(
            target,
            predictions,
            labels=evaluation_labels,
            zero_division=0,
        )
    )
    return metrics

"""Small dependency-light baseline model used as a production contract."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MajorityClassClassifier:
    """A deterministic majority-class classifier.

    This model is not meant to win the Datathon. It exists so the MLOps pipeline
    has a stable baseline before stronger models are introduced.
    """

    majority_class: Any | None = None
    classes_: list[Any] = field(default_factory=list)
    class_probabilities_: dict[Any, float] = field(default_factory=dict)

    def fit(self, x: Sequence[Any], y: Sequence[Any]) -> MajorityClassClassifier:
        """Fit by storing class frequencies."""
        if len(y) == 0:
            raise ValueError("Cannot fit baseline with empty target")

        counts = Counter(y)
        self.majority_class = counts.most_common(1)[0][0]
        self.classes_ = sorted(counts.keys())
        total = sum(counts.values())
        self.class_probabilities_ = {label: count / total for label, count in counts.items()}
        return self

    def predict(self, x: Sequence[Any]) -> list[Any]:
        """Return the majority class for every input row."""
        if self.majority_class is None:
            raise ValueError("Model is not fitted")
        return [self.majority_class for _ in range(len(x))]

    def predict_proba(self, x: Sequence[Any]) -> list[list[float]]:
        """Return fitted class probabilities for every input row."""
        if not self.class_probabilities_:
            raise ValueError("Model is not fitted")
        row = [self.class_probabilities_.get(label, 0.0) for label in self.classes_]
        return [row[:] for _ in range(len(x))]


def binary_classification_metrics(y_true: Sequence[Any], y_pred: Sequence[Any]) -> dict[str, float]:
    """Compute simple binary metrics without external dependencies."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on empty inputs")

    labels = sorted(set(y_true) | set(y_pred))
    positive_label = labels[-1]

    tp = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == pred == positive_label)
    tn = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == pred != positive_label)
    fp = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth != positive_label and pred == positive_label)
    fn = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == positive_label and pred != positive_label)

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

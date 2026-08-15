from __future__ import annotations

from datathon_fase5.models.baseline import MajorityClassClassifier, binary_classification_metrics


def test_majority_classifier_predicts_majority_class() -> None:
    model = MajorityClassClassifier().fit([{}, {}, {}], [0, 1, 1])
    assert model.predict([{}, {}]) == [1, 1]


def test_binary_metrics_are_computed() -> None:
    metrics = binary_classification_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


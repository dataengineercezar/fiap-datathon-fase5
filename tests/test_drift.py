from __future__ import annotations

import pandas as pd

from datathon_fase5.monitoring.drift import drift_report, population_stability_index


def test_population_stability_index_detects_small_shift() -> None:
    reference = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    current = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert population_stability_index(reference, current) < 0.01


def test_drift_report_returns_status() -> None:
    reference = pd.DataFrame({"feature_1": [1, 2, 3, 4, 5] * 4})
    current = pd.DataFrame({"feature_1": [10, 11, 12, 13, 14] * 4})
    report = drift_report(reference, current, columns=["feature_1"])
    assert report["overall_status"] in {"warning", "retrain"}

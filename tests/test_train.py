from __future__ import annotations

import json

import pandas as pd

from datathon_fase5.models import train


def test_train_baseline_writes_metrics(tmp_path, monkeypatch) -> None:
    data_path = tmp_path / "train.csv"
    output_path = tmp_path / "metrics.json"
    model_output_path = tmp_path / "model.joblib"
    pd.DataFrame(
        {
            "feature_1": [0.1, 0.2, 0.3, 0.4, 0.5],
            "feature_2": [1, 2, 3, 4, 5],
            "target": [0, 1, 1, 0, 1],
        }
    ).to_csv(data_path, index=False)

    monkeypatch.setattr(train, "_try_import_mlflow", lambda: None)
    metrics = train.train_baseline(
        data_path,
        "target",
        output_path=output_path,
        model_output_path=model_output_path,
    )

    assert output_path.exists()
    assert model_output_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8")) == metrics
    assert "f1" in metrics

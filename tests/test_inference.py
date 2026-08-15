from __future__ import annotations

import pandas as pd

from datathon_fase5.data.synthetic import generate_customer_risk_data
from datathon_fase5.models import train
from datathon_fase5.models.inference import load_model, predict_records


def test_load_model_missing_returns_none(tmp_path) -> None:
    assert load_model(tmp_path / "missing.joblib") is None


def test_predict_records_uses_fallback_when_model_missing() -> None:
    assert predict_records(None, [{"feature": 1}, {"feature": 2}]) == [0, 0]
    assert predict_records(None, []) == []


def test_predict_records_with_trained_model(tmp_path, monkeypatch) -> None:
    data_path = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    output_path = tmp_path / "metrics.json"
    df = generate_customer_risk_data(rows=120, seed=11)
    df.to_csv(data_path, index=False)
    monkeypatch.setattr(train, "_try_import_mlflow", lambda: None)
    train.train_baseline(data_path, "risk_event", output_path=output_path, model_output_path=model_path)

    model = load_model(model_path)
    records = pd.read_csv(data_path).drop(columns=["risk_event"]).head(3).to_dict("records")
    predictions = predict_records(model, records)
    assert len(predictions) == 3

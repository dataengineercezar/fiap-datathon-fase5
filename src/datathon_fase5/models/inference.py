"""Inference utilities for trained tabular models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from datathon_fase5.features.feature_engineering import compute_features
from datathon_fase5.models.train import _drop_identifier_columns


def load_model(model_path: Path) -> Any | None:
    """Load a model artifact if present."""
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict_records(model: Any | None, records: list[dict[str, Any]]) -> list[int]:
    """Predict from JSON-like records with a deterministic fallback."""
    if model is None:
        return [0 for _ in records]
    if not records:
        return []
    features = _drop_identifier_columns(compute_features(pd.DataFrame(records)))
    predictions = model.predict(features)
    return [int(value) for value in predictions]

"""Training entry point with optional MLflow tracking."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from datathon_fase5.features.feature_engineering import compute_features, split_features_target

logger = logging.getLogger(__name__)


def _read_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _try_import_mlflow() -> Any | None:
    try:
        import mlflow  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("MLflow is not installed. Training will continue without remote tracking.")
        return None
    return mlflow


def _drop_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    identifier_columns = [
        column for column in df.columns if column.endswith("_id") or column.endswith("_ref")
    ]
    return df.drop(columns=identifier_columns)


def build_sklearn_pipeline(x: pd.DataFrame, random_state: int = 42) -> Pipeline:
    """Build a robust baseline pipeline for mixed tabular data."""
    numeric_columns = x.select_dtypes(include="number").columns.tolist()
    categorical_columns = x.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        n_estimators=160,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def classification_metrics(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute classification metrics used in model selection."""
    y_pred = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    if hasattr(model, "predict_proba") and len(set(y_test.tolist())) > 1:
        y_score = model.predict_proba(x_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_score))
    return metrics


def _stratify_target(y: pd.Series, test_size: float) -> pd.Series | None:
    class_counts = y.value_counts()
    n_test = math.ceil(len(y) * test_size)
    if y.nunique() <= 1 or class_counts.min() < 2 or n_test < y.nunique():
        return None
    return y


def train_baseline(
    data_path: Path,
    target_col: str,
    model_name: str = "bank-marketing-propensity-baseline",
    test_size: float = 0.2,
    output_path: Path = Path("artifacts/metrics.json"),
    model_output_path: Path = Path("artifacts/model.joblib"),
    random_state: int = 42,
) -> dict[str, float]:
    """Train the baseline model and persist metrics."""
    df = _read_dataframe(data_path)
    features_df = compute_features(df)
    x, y = split_features_target(features_df, target_col)
    x = _drop_identifier_columns(x)

    stratify = _stratify_target(y, test_size)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    model = build_sklearn_pipeline(x_train, random_state=random_state)
    model.fit(x_train, y_train)
    metrics = classification_metrics(model, x_test, y_test)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(model, model_output_path)

    mlflow = _try_import_mlflow()
    if mlflow is not None:
        try:
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri()))
            mlflow.set_experiment("datathon-fase5")
            with mlflow.start_run(run_name=model_name):
                mlflow.log_params(
                    {
                        "model_name": model_name,
                        "test_size": test_size,
                        "random_state": random_state,
                        "n_rows": len(features_df),
                        "n_features": len(x.columns),
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.set_tags(
                    {
                        "model_name": model_name,
                        "model_type": "classification",
                        "framework": "scikit-learn",
                        "owner": "grupo-xx",
                        "phase": "datathon-fase05",
                        "risk_level": "medium",
                        "training_data_version": os.getenv("DVC_DATA_VERSION", "local"),
                        "git_sha": os.getenv("GITHUB_SHA", "local"),
                    }
                )
                mlflow.log_artifact(str(output_path))
                mlflow.log_artifact(str(model_output_path))
                mlflow.sklearn.log_model(model, "model")
        except Exception as exc:  # pragma: no cover - depends on local MLflow backend
            logger.warning("MLflow tracking failed; local model artifacts were still written: %s", exc)

    logger.info("Baseline trained with metrics: %s", metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--model-name", default="bank-marketing-propensity-baseline")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--model-output", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    args = parse_args()
    train_baseline(
        data_path=args.data,
        target_col=args.target,
        model_name=args.model_name,
        test_size=args.test_size,
        output_path=args.output,
        model_output_path=args.model_output,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()

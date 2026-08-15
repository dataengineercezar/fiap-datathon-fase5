"""Feature engineering contracts for the Datathon pipeline."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_BASE_COLUMNS: tuple[str, ...] = ()
SYNTHETIC_DOMAIN_COLUMNS = ("monthly_income", "total_debt", "tenure_months", "products_count")


def validate_input_schema(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_BASE_COLUMNS,
) -> None:
    """Validate minimal columns before feature transformation."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Input dataframe is empty")


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic baseline features.

    The current implementation is intentionally simple. It gives the project a
    tested production contract while the company-specific feature set is still
    being defined.
    """
    validate_input_schema(df)
    result = df.copy()

    numeric_columns = result.select_dtypes(include="number").columns
    for column in numeric_columns:
        median_value = result[column].median()
        result[column] = result[column].fillna(median_value)

    categorical_columns = result.select_dtypes(exclude="number").columns
    for column in categorical_columns:
        result[column] = result[column].fillna("missing").astype(str)

    if {"feature_1", "feature_2"}.issubset(result.columns):
        result["feature_1_x_feature_2"] = result["feature_1"] * result["feature_2"]
        result["feature_1_squared"] = result["feature_1"] ** 2
        result["feature_2_log1p"] = result["feature_2"].clip(lower=0).map(math.log1p)

    if set(SYNTHETIC_DOMAIN_COLUMNS).issubset(result.columns):
        result["debt_to_income"] = result["total_debt"] / result["monthly_income"].clip(lower=1)
        result["tenure_years"] = result["tenure_months"] / 12
        result["income_per_product"] = result["monthly_income"] / result["products_count"].clip(lower=1)

    if "credit_score" in result.columns:
        result["credit_score_band"] = pd.cut(
            result["credit_score"],
            bins=[0, 580, 670, 740, 1000],
            labels=["high_risk", "medium", "good", "excellent"],
            include_lowest=True,
        ).astype(str)

    logger.info("Computed %d feature rows and %d columns", len(result), len(result.columns))
    return result


def split_features_target(
    df: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split features and target with explicit validation."""
    if target_col not in df.columns:
        raise ValueError(f"Target column not found: {target_col}")
    features = df.drop(columns=[target_col])
    target = df[target_col]
    return features, target

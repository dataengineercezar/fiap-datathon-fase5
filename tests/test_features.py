from __future__ import annotations

import pandas as pd
import pytest

from datathon_fase5.features.feature_engineering import compute_features, split_features_target


def test_compute_features_preserves_row_count(sample_data: pd.DataFrame) -> None:
    result = compute_features(sample_data)
    assert len(result) == len(sample_data)


def test_compute_features_adds_expected_columns(sample_data: pd.DataFrame) -> None:
    result = compute_features(sample_data)
    assert "feature_1_x_feature_2" in result.columns
    assert "feature_1_squared" in result.columns
    assert "feature_2_log1p" in result.columns


def test_compute_features_removes_nulls(sample_data: pd.DataFrame) -> None:
    result = compute_features(sample_data)
    assert result.isnull().sum().sum() == 0


def test_split_features_target(sample_data: pd.DataFrame) -> None:
    result = compute_features(sample_data)
    features, target = split_features_target(result, "target")
    assert "target" not in features.columns
    assert len(target) == len(result)


def test_empty_dataframe_raises(sample_data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Input dataframe is empty"):
        compute_features(sample_data.iloc[0:0])

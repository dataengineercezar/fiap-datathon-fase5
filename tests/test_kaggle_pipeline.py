from __future__ import annotations

import pandas as pd

from datathon_fase5.data.kaggle_bank_marketing import (
    generate_bank_marketing_sample,
    process_bank_marketing,
)


def test_generate_bank_marketing_sample_contains_duration_and_target() -> None:
    df = generate_bank_marketing_sample(rows=30, seed=5)
    assert "duration" in df.columns
    assert "y" in df.columns
    assert len(df) == 30


def test_process_bank_marketing_removes_duration_and_creates_target(tmp_path) -> None:
    raw_path = tmp_path / "bank.csv"
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    generate_bank_marketing_sample(rows=50, seed=5).to_csv(raw_path, index=False, sep=";")
    paths = process_bank_marketing(
        input_path=raw_path,
        output_path=tmp_path / "processed.csv",
        metadata_path=tmp_path / "metadata.json",
        reference_output_path=reference_path,
        current_output_path=current_path,
    )
    processed = pd.read_csv(paths["processed"])
    assert "duration" not in processed.columns
    assert "converted" in processed.columns
    assert "customer_ref" in processed.columns
    assert paths["metadata"].exists()
    assert paths["reference"].exists()
    assert paths["current"].exists()

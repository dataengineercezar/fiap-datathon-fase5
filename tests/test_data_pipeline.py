from __future__ import annotations

from datathon_fase5.data.eda import generate_eda_report
from datathon_fase5.data.synthetic import generate_customer_risk_data, write_demo_datasets


def test_generate_customer_risk_data_has_expected_columns() -> None:
    df = generate_customer_risk_data(rows=50, seed=7)
    assert len(df) == 50
    assert "risk_event" in df.columns
    assert set(df["risk_event"].unique()).issubset({0, 1})


def test_write_demo_datasets_and_eda_report(tmp_path) -> None:
    paths = write_demo_datasets(output_dir=tmp_path / "processed", rows=80, seed=3)
    assert paths["train"].exists()
    assert paths["current"].exists()
    report = generate_eda_report(paths["train"], "risk_event", tmp_path / "eda.md")
    assert "Target Balance" in report

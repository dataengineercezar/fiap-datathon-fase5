"""Generate a lightweight EDA report in Markdown."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def _read_dataframe(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _format_series(series: pd.Series, limit: int = 10) -> str:
    lines = []
    for key, value in series.head(limit).items():
        lines.append(f"- `{key}`: {value}")
    return "\n".join(lines) if lines else "- No values"


def generate_eda_report(
    data_path: Path,
    target_col: str,
    output_path: Path = Path("docs/eda_report.md"),
) -> str:
    """Create a Markdown EDA report with quality and business signals."""
    df = _read_dataframe(data_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    missing = df.isnull().sum().sort_values(ascending=False)
    numeric_summary = df.select_dtypes(include="number").describe().transpose()
    class_balance = df[target_col].value_counts(normalize=True).sort_index() if target_col in df else pd.Series(dtype=float)
    correlations = (
        df.select_dtypes(include="number")
        .corr(numeric_only=True)[target_col]
        .drop(labels=[target_col], errors="ignore")
        .abs()
        .sort_values(ascending=False)
        if target_col in df.select_dtypes(include="number").columns
        else pd.Series(dtype=float)
    )

    report = f"""# EDA Report

## Dataset

- Path: `{data_path}`
- Rows: {len(df)}
- Columns: {len(df.columns)}
- Target: `{target_col}`

## Target Balance

{_format_series(class_balance)}

## Missing Values

{_format_series(missing[missing > 0])}

## Top Numeric Correlations With Target

{_format_series(correlations)}

## Numeric Summary

```text
{numeric_summary.round(3).to_string()}
```

## Notes

This report is generated automatically and should be reviewed before each demo.
Review leakage, suitability and monitoring notes in `docs/model_card.md` and
`docs/system_card.md` whenever the Kaggle source or synthetic policy changes.
"""
    output_path.write_text(report, encoding="utf-8")
    logger.info("EDA report written to %s", output_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/eda_report.md"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    generate_eda_report(args.data, args.target, args.output)


if __name__ == "__main__":
    main()

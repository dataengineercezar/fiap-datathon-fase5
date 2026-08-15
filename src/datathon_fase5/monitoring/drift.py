"""Drift detection utilities.

PSI is implemented directly so the project has a local, auditable drift signal.
Evidently can be added on top for richer HTML reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compute PSI for one numeric column."""
    reference = reference.dropna()
    current = current.dropna()
    if reference.empty or current.empty:
        raise ValueError("Reference and current series must not be empty")

    quantiles = reference.quantile([i / bins for i in range(bins + 1)]).drop_duplicates()
    edges = sorted(float(value) for value in quantiles.tolist())
    if len(edges) == 1:
        edges = [-math.inf, edges[0], math.inf]
    elif len(edges) == 2:
        midpoint = sum(edges) / 2
        edges = [-math.inf, midpoint, math.inf]
    else:
        edges[0] = -math.inf
        edges[-1] = math.inf

    ref_counts = pd.cut(reference, edges, include_lowest=True).value_counts(sort=False)
    cur_counts = pd.cut(current, edges, include_lowest=True).value_counts(sort=False)

    ref_pct = (ref_counts / ref_counts.sum()).clip(lower=epsilon)
    cur_pct = (cur_counts / cur_counts.sum()).reindex(ref_pct.index, fill_value=epsilon).clip(lower=epsilon)

    total = 0.0
    for ref_value, cur_value in zip(ref_pct.tolist(), cur_pct.tolist(), strict=True):
        ratio = cur_value / ref_value
        total += (cur_value - ref_value) * math.log(ratio)
    return float(total)


def drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: list[str] | None = None,
    warning_psi: float = 0.10,
    retrain_psi: float = 0.20,
) -> dict[str, object]:
    """Build a PSI drift report for numeric columns."""
    selected_columns = columns or list(reference_df.select_dtypes(include="number").columns)
    column_reports: dict[str, dict[str, float | str]] = {}

    for column in selected_columns:
        if column not in reference_df.columns or column not in current_df.columns:
            continue
        psi = population_stability_index(reference_df[column], current_df[column])
        status = "ok"
        if psi > retrain_psi:
            status = "retrain"
        elif psi > warning_psi:
            status = "warning"
        column_reports[column] = {"psi": psi, "status": status}

    overall_status = "ok"
    if any(report["status"] == "retrain" for report in column_reports.values()):
        overall_status = "retrain"
    elif any(report["status"] == "warning" for report in column_reports.values()):
        overall_status = "warning"

    return {"overall_status": overall_status, "columns": column_reports}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/drift_report.json"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    args = parse_args()
    reference_df = pd.read_csv(args.reference)
    current_df = pd.read_csv(args.current)
    report = drift_report(reference_df, current_df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Drift report written to %s", args.output)


if __name__ == "__main__":
    main()

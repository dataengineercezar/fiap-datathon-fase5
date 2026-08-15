"""Synthetic data generator for the Datathon vertical slice.

The generated dataset models a financial customer risk problem. It is not a
substitute for company data; it is a controlled fixture for end-to-end MLOps
development while the official dataset is unavailable.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REGIONS = np.array(["sudeste", "sul", "nordeste", "centro-oeste", "norte"])
CHANNELS = np.array(["app", "web", "branch", "partner"])
EMPLOYMENT = np.array(["formal", "self_employed", "informal", "retired"])


def _sigmoid(value: Any) -> Any:
    return 1 / (1 + np.exp(-value))


def generate_customer_risk_data(
    rows: int = 1500,
    seed: int = 42,
    drift: bool = False,
) -> pd.DataFrame:
    """Generate a deterministic customer risk dataset."""
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 74, rows)
    tenure_months = rng.integers(1, 144, rows)
    monthly_income = rng.lognormal(mean=8.25, sigma=0.55, size=rows).round(2)
    total_debt = (monthly_income * rng.gamma(shape=1.8, scale=0.75, size=rows)).round(2)
    credit_score = rng.normal(loc=650, scale=85, size=rows).clip(300, 900).round(0)
    late_payments_12m = rng.poisson(lam=1.2, size=rows).clip(0, 12)
    products_count = rng.integers(1, 6, rows)
    has_recent_complaint = rng.binomial(1, 0.16, rows)
    region = rng.choice(REGIONS, rows, p=[0.48, 0.18, 0.17, 0.10, 0.07])
    channel = rng.choice(CHANNELS, rows, p=[0.58, 0.26, 0.10, 0.06])
    employment_status = rng.choice(EMPLOYMENT, rows, p=[0.56, 0.22, 0.14, 0.08])

    if drift:
        credit_score = (credit_score - rng.normal(loc=35, scale=12, size=rows)).clip(300, 900)
        late_payments_12m = (late_payments_12m + rng.poisson(lam=1.4, size=rows)).clip(0, 12)
        has_recent_complaint = rng.binomial(1, 0.27, rows)
        channel = rng.choice(CHANNELS, rows, p=[0.42, 0.35, 0.11, 0.12])

    debt_to_income = total_debt / np.maximum(monthly_income, 1)
    risk_logit = (
        -2.7
        + 0.95 * debt_to_income
        + 0.42 * late_payments_12m
        + 0.75 * has_recent_complaint
        - 0.007 * (credit_score - 650)
        - 0.006 * tenure_months
        + 0.22 * (employment_status == "informal")
        + 0.18 * (channel == "partner")
    )
    probability = _sigmoid(risk_logit)
    risk_event = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:06d}" for i in range(rows)],
            "age": age,
            "monthly_income": monthly_income,
            "total_debt": total_debt,
            "credit_score": credit_score.astype(int),
            "late_payments_12m": late_payments_12m.astype(int),
            "products_count": products_count.astype(int),
            "tenure_months": tenure_months.astype(int),
            "region": region,
            "channel": channel,
            "employment_status": employment_status,
            "has_recent_complaint": has_recent_complaint.astype(int),
            "risk_event": risk_event.astype(int),
        }
    )


def write_demo_datasets(
    output_dir: Path = Path("data/processed"),
    rows: int = 1500,
    seed: int = 42,
) -> dict[str, Path]:
    """Write train and drifted current datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    current_path = output_dir / "current.csv"
    metadata_path = output_dir / "synthetic_metadata.json"

    train_df = generate_customer_risk_data(rows=rows, seed=seed, drift=False)
    current_df = generate_customer_risk_data(rows=max(200, rows // 3), seed=seed + 7, drift=True)
    train_df.to_csv(train_path, index=False)
    current_df.to_csv(current_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "domain": "financial_customer_risk",
                "rows_train": len(train_df),
                "rows_current": len(current_df),
                "target": "risk_event",
                "seed": seed,
                "note": "Synthetic data for local MLOps development.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Synthetic datasets written to %s", output_dir)
    return {"train": train_path, "current": current_path, "metadata": metadata_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    write_demo_datasets(output_dir=args.output_dir, rows=args.rows, seed=args.seed)


if __name__ == "__main__":
    main()

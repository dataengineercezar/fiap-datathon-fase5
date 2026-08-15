"""Bank Marketing ingestion and processing.

This module supports a real Kaggle CSV when available and a deterministic
schema-compatible fallback for local development.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RAW_CANDIDATES = (
    Path("data/kaggle/bank-full.csv"),
    Path("data/kaggle/bank.csv"),
    Path("data/kaggle/bank-additional-full.csv"),
    Path("data/kaggle/bank-additional.csv"),
)

LEAKAGE_COLUMNS = ("duration",)


def generate_bank_marketing_sample(rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate a Bank Marketing-like sample for offline development."""
    rng = np.random.default_rng(seed)
    jobs = np.array(["admin.", "technician", "services", "management", "blue-collar", "retired"])
    marital = np.array(["single", "married", "divorced"])
    education = np.array(["primary", "secondary", "tertiary", "unknown"])
    contact = np.array(["cellular", "telephone", "unknown"])
    month = np.array(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
    poutcome = np.array(["unknown", "failure", "success", "other"])

    age = rng.integers(18, 78, rows)
    balance = rng.normal(1450, 2300, rows).round(0).astype(int)
    campaign = rng.poisson(2.3, rows).clip(1, 12)
    pdays = rng.choice([-1, 7, 14, 30, 60, 90, 180], size=rows, p=[0.72, 0.05, 0.05, 0.06, 0.05, 0.04, 0.03])
    previous = np.where(pdays == -1, 0, rng.poisson(1.1, rows)).clip(0, 8)
    default = rng.choice(["yes", "no"], size=rows, p=[0.03, 0.97])
    housing = rng.choice(["yes", "no"], size=rows, p=[0.56, 0.44])
    loan = rng.choice(["yes", "no"], size=rows, p=[0.16, 0.84])
    job = rng.choice(jobs, size=rows, p=[0.18, 0.19, 0.13, 0.18, 0.22, 0.10])
    marital_status = rng.choice(marital, size=rows, p=[0.31, 0.57, 0.12])
    education_level = rng.choice(education, size=rows, p=[0.16, 0.52, 0.25, 0.07])
    contact_type = rng.choice(contact, size=rows, p=[0.62, 0.10, 0.28])
    month_value = rng.choice(month, size=rows)
    poutcome_value = rng.choice(poutcome, size=rows, p=[0.72, 0.14, 0.08, 0.06])

    logit = (
        -2.4
        + 0.55 * (poutcome_value == "success")
        + 0.25 * (contact_type == "cellular")
        + 0.22 * (education_level == "tertiary")
        + 0.18 * (job == "retired")
        - 0.35 * (loan == "yes")
        - 0.22 * (housing == "yes")
        - 0.08 * campaign
        + 0.00008 * balance
        + rng.normal(0, 0.35, rows)
    )
    probability = 1 / (1 + np.exp(-logit))
    converted = rng.binomial(1, probability)
    duration = rng.gamma(shape=2.4, scale=90, size=rows).round(0).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "job": job,
            "marital": marital_status,
            "education": education_level,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact_type,
            "day": rng.integers(1, 31, rows),
            "month": month_value,
            "duration": duration,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome_value,
            "y": np.where(converted == 1, "yes", "no"),
        }
    )


def find_kaggle_csv() -> Path | None:
    """Return the first locally available Kaggle CSV."""
    for candidate in RAW_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def read_bank_marketing_csv(path: Path) -> pd.DataFrame:
    """Read Bank Marketing CSV with separator auto-detection."""
    return pd.read_csv(path, sep=None, engine="python")


def process_bank_marketing(
    input_path: Path | None = None,
    output_path: Path = Path("data/processed/bank_marketing_processed.csv"),
    metadata_path: Path = Path("data/processed/bank_marketing_metadata.json"),
    fallback_rows: int = 2500,
    seed: int = 42,
    reference_output_path: Path | None = None,
    current_output_path: Path | None = None,
    current_fraction: float = 0.20,
) -> dict[str, Path]:
    """Process a Kaggle Bank Marketing dataset without post-contact leakage."""
    if not 0 < current_fraction < 1:
        raise ValueError("current_fraction must be between 0 and 1.")
    source_path = input_path or find_kaggle_csv()
    if source_path and source_path.exists():
        raw_df = read_bank_marketing_csv(source_path)
        source_type = "kaggle-local"
        source = str(source_path)
    else:
        raw_df = generate_bank_marketing_sample(rows=fallback_rows, seed=seed)
        source_type = "synthetic-schema-compatible"
        source = "generated"

    processed_df = raw_df.copy()
    target_col = "y" if "y" in processed_df.columns else "deposit"
    if target_col not in processed_df.columns:
        raise ValueError("Expected target column `y` or `deposit` in Bank Marketing dataset.")

    dropped_leakage = [column for column in LEAKAGE_COLUMNS if column in processed_df.columns]
    processed_df = processed_df.drop(columns=dropped_leakage)
    processed_df["converted"] = processed_df[target_col].astype(str).str.lower().isin(["yes", "1", "true"]).astype(int)
    processed_df = processed_df.drop(columns=[target_col])
    processed_df.insert(0, "customer_ref", [f"BM-{idx:06d}" for idx in range(len(processed_df))])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(output_path, index=False)
    written_paths = {"processed": output_path, "metadata": metadata_path}
    if reference_output_path and current_output_path:
        current_rows = max(1, int(round(len(processed_df) * current_fraction)))
        reference_df = processed_df.iloc[:-current_rows].copy()
        current_df = processed_df.iloc[-current_rows:].copy()
        reference_output_path.parent.mkdir(parents=True, exist_ok=True)
        current_output_path.parent.mkdir(parents=True, exist_ok=True)
        reference_df.to_csv(reference_output_path, index=False)
        current_df.to_csv(current_output_path, index=False)
        written_paths["reference"] = reference_output_path
        written_paths["current"] = current_output_path
    metadata_path.write_text(
        json.dumps(
            {
                "source_type": source_type,
                "source": source,
                "kaggle_reference": "https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing",
                "target": "converted",
                "rows": len(processed_df),
                "columns": list(processed_df.columns),
                "dropped_leakage_columns": dropped_leakage,
                "seed": seed if source_type.startswith("synthetic") else None,
                "monitoring_reference": str(reference_output_path) if reference_output_path else None,
                "monitoring_current": str(current_output_path) if current_output_path else None,
                "current_fraction": current_fraction,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Processed Bank Marketing data written to %s", output_path)
    return written_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/processed/bank_marketing_processed.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/bank_marketing_metadata.json"))
    parser.add_argument("--fallback-rows", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-output", type=Path, default=None)
    parser.add_argument("--current-output", type=Path, default=None)
    parser.add_argument("--current-fraction", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    process_bank_marketing(
        args.input,
        args.output,
        args.metadata,
        args.fallback_rows,
        args.seed,
        args.reference_output,
        args.current_output,
        args.current_fraction,
    )


if __name__ == "__main__":
    main()

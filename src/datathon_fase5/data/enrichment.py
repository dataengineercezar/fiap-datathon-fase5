"""Synthetic adaptive experimentation layer for financial offers."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OFFER_CATALOG: list[dict[str, Any]] = [
    {
        "offer_id": "term_deposit_standard",
        "offer_name": "Deposito a prazo padrao",
        "channel": "cellular",
        "suitability_segment": "cellular_ready",
        "risk_level": "low",
    },
    {
        "offer_id": "term_deposit_bonus",
        "offer_name": "Deposito a prazo com bonus de relacionamento",
        "channel": "cellular",
        "suitability_segment": "prior_success",
        "risk_level": "medium",
    },
    {
        "offer_id": "education_content",
        "offer_name": "Conteudo educativo de planejamento financeiro",
        "channel": "web",
        "suitability_segment": "low_confidence",
        "risk_level": "low",
    },
    {
        "offer_id": "advisor_callback",
        "offer_name": "Retorno consultivo com especialista",
        "channel": "telephone",
        "suitability_segment": "needs_guidance",
        "risk_level": "medium",
    },
]

def offer_catalog_dataframe() -> pd.DataFrame:
    """Return the synthetic offer catalog."""
    return pd.DataFrame(OFFER_CATALOG)


def customer_segment(row: pd.Series) -> str:
    """Assign an operational segment using only fields available in the real Kaggle dataset."""
    previous = int(row.get("previous", 0))
    poutcome = str(row.get("poutcome", "nonexistent"))
    contact = str(row.get("contact", "unknown"))
    campaign = int(row.get("campaign", 0))

    if previous > 0 and poutcome == "success":
        return "prior_success"

    if contact == "cellular" and campaign <= 2:
        return "cellular_ready"

    if contact == "unknown" or campaign > 4 or poutcome == "failure":
        return "low_confidence"

    return "needs_guidance"

def reward_probability(context: pd.Series | dict[str, Any], offer_id: str) -> float:
    """Estimate synthetic reward probability for a context/offer pair."""
    row = pd.Series(context)
    base = 0.045 + 0.20 * int(row.get("converted", 0))
    segment = customer_segment(row)
    catalog = {offer["offer_id"]: offer for offer in OFFER_CATALOG}
    offer = catalog[offer_id]

    lift = 0.0
    if offer["suitability_segment"] == segment:
        lift += 0.11
    if offer["channel"] == row.get("contact"):
        lift += 0.04
    if (
        offer_id == "term_deposit_bonus"
        and int(row.get("previous", 0)) > 0
        and row.get("poutcome") == "success"
    ):
        lift += 0.06
    if offer_id == "advisor_callback" and int(row.get("campaign", 0)) <= 2:
        lift += 0.03
    if offer_id == "education_content" and row.get("poutcome") == "failure":
        lift += 0.04
    if row.get("loan") == "yes" and offer["risk_level"] == "medium":
        lift -= 0.04
    if row.get("default") == "yes":
        lift -= 0.08

    return float(np.clip(base + lift, 0.01, 0.85))


def _sample_offer(rng: np.random.Generator, row: pd.Series) -> str:
    offer_ids = [offer["offer_id"] for offer in OFFER_CATALOG]
    probabilities = np.array([reward_probability(row, offer_id) for offer_id in offer_ids])
    probabilities = probabilities / probabilities.sum()
    return str(rng.choice(offer_ids, p=probabilities))


def generate_enrichment(
    processed_path: Path = Path("data/processed/bank_marketing_processed.csv"),
    output_dir: Path = Path("data/synthetic_enrichment"),
    reports_dir: Path = Path("reports"),
    rows: int | None = None,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate offer catalog, impression events and delayed rewards."""
    rng = np.random.default_rng(seed)
    processed_df = pd.read_csv(processed_path)
    sampled_df = processed_df.head(rows) if rows is not None else processed_df

    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    catalog_df = offer_catalog_dataframe()
    events: list[dict[str, Any]] = []
    delayed_rewards: list[dict[str, Any]] = []

    for idx, row in sampled_df.reset_index(drop=True).iterrows():
        offer_id = _sample_offer(rng, row)
        probability = reward_probability(row, offer_id)
        reward = int(rng.random() < probability)
        event_id = f"EVT-{idx:07d}"
        reward_delay_days = int(rng.choice([0, 1, 3, 7, 14, 30], p=[0.12, 0.20, 0.24, 0.22, 0.14, 0.08]))
        events.append(
            {
                "event_id": event_id,
                "customer_ref": row["customer_ref"],
                "offer_id": offer_id,
                "segment": customer_segment(row),
                "decision_channel": row.get("contact", "unknown"),
                "propensity_proxy": float(row.get("converted", 0)),
                "reward_probability": probability,
                "impression_ts": f"2026-05-{(idx % 28) + 1:02d}T10:00:00",
                "policy_version": "synthetic-logging-v1",
            }
        )
        delayed_rewards.append(
            {
                "event_id": event_id,
                "reward": reward,
                "reward_type": "conversion",
                "observed_after_days": reward_delay_days,
                "is_delayed": reward_delay_days > 0,
            }
        )

    catalog_path = output_dir / "offer_catalog.csv"
    events_path = output_dir / "offer_events.csv"
    rewards_path = output_dir / "delayed_rewards.csv"
    report_path = reports_dir / "data-generation.md"
    catalog_df.to_csv(catalog_path, index=False)
    pd.DataFrame(events).to_csv(events_path, index=False)
    pd.DataFrame(delayed_rewards).to_csv(rewards_path, index=False)
    report_path.write_text(_data_generation_report(processed_path, len(events), seed), encoding="utf-8")
    logger.info("Synthetic enrichment written to %s", output_dir)
    return {
        "offer_catalog": catalog_path,
        "offer_events": events_path,
        "delayed_rewards": rewards_path,
        "report": report_path,
    }


def _data_generation_report(processed_path: Path, rows: int, seed: int) -> str:
    return f"""# Data Generation

## Source

- Processed source: `{processed_path}`
- Synthetic events: {rows}
- Seed: {seed}

## Hypotheses

- `duration` is excluded before decisioning because it is post-contact leakage.
- Offers are synthetic and intentionally generic.
- Rewards are probabilistic and delayed to emulate real campaign feedback.
- Segments are operational and synthetic, not protected attributes.

## Generated Files

- `data/synthetic_enrichment/offer_catalog.csv`
- `data/synthetic_enrichment/offer_events.csv`
- `data/synthetic_enrichment/delayed_rewards.csv`

## Risks and Limitations

- Synthetic rewards are useful for MLOps validation, not production claims.
- Final business conclusions must be revisited with the real Kaggle extract and
  professor-approved assumptions.
- Sensitive decisions require human approval and suitability review.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/bank_marketing_processed.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic_enrichment"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    generate_enrichment(args.processed, args.output_dir, args.reports_dir, args.rows, args.seed)


if __name__ == "__main__":
    main()

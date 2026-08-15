"""Offline policy evaluation for adaptive offer policies."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from datathon_fase5.policies.bandit import (
    FixedBaselinePolicy,
    NilosUCBPolicy,
    OfferPolicy,
    SegmentBaselinePolicy,
    ThompsonSamplingPolicy,
    best_offer_for_context,
    simulate_policy,
)

logger = logging.getLogger(__name__)


def write_golden_cases(
    processed_df: pd.DataFrame,
    output_path: Path = Path("data/golden_set/evaluation_cases.jsonl"),
    size: int = 5,
) -> Path:
    """Write golden set cases for policy decision evaluation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    sample = processed_df.head(size).reset_index(drop=True)
    for idx, context in sample.iterrows():
        expected_offer, expected_probability = best_offer_for_context(context)
        records.append(
            {
                "case_id": f"CASE-{idx:03d}",
                "context": context.drop(labels=["converted"], errors="ignore").to_dict(),
                "expected_action": expected_offer,
                "expected_reward_probability": round(expected_probability, 4),
                "justification": "Expected action maximizes the synthetic reward model for this context.",
                "acceptance_criteria": (
                    "Policy action must be valid and reason codes must explain segment/channel fit."
                ),
            }
        )
    output_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return output_path


def run_policy_evaluation(
    processed_path: Path = Path("data/processed/bank_marketing_processed.csv"),
    metrics_path: Path = Path("artifacts/policy_metrics.json"),
    report_path: Path = Path("reports/offline-evaluation.md"),
    golden_path: Path = Path("data/golden_set/evaluation_cases.jsonl"),
    seed: int = 42,
) -> dict[str, dict[str, float | str]]:
    """Compare deterministic baseline, Thompson Sampling and Nilos-UCB."""
    processed_df = pd.read_csv(processed_path)
    thompson_policy = ThompsonSamplingPolicy(seed=seed)

    policies: list[OfferPolicy] = [
        FixedBaselinePolicy(),
        SegmentBaselinePolicy(),
        thompson_policy,
        NilosUCBPolicy(),
    ] 
    results = {policy.name: simulate_policy(policy, processed_df, seed=seed) for policy in policies}

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    thompson_state_path = Path("artifacts/thompson_policy_state.json")
    thompson_state_path.parent.mkdir(parents=True, exist_ok=True)

    thompson_state = {
        "policy": "thompson_sampling",
        "policy_version": "thompson-sampling-v1",
        "seed": seed,
        "alpha": thompson_policy.alpha,
        "beta": thompson_policy.beta,
    }

    thompson_state_path.write_text(
        json.dumps(thompson_state, indent=2),
        encoding="utf-8",
    )
    write_golden_cases(processed_df, golden_path)
    report_path.write_text(_offline_report(results, golden_path), encoding="utf-8")
    logger.info("Offline policy metrics written to %s", metrics_path)
    return results


def _offline_report(results: dict[str, dict[str, float | str]], golden_path: Path) -> str:
    rows = "\n".join(
        f"| {name} | {metrics['conversion_rate']:.4f} | {metrics['total_reward']:.0f} | "
        f"{metrics['cumulative_regret']:.4f} | {metrics['exploration_rate']:.4f} |"
        for name, metrics in results.items()
    )
    return f"""# Offline Policy Evaluation

## Metrics

| Policy | Conversion Rate | Total Reward | Cumulative Regret | Exploration Rate |
| --- | ---: | ---: | ---: | ---: |
{rows}

## Algorithms

- `static_baseline`: one deterministic default offer for every context.
- `segment_baseline`: deterministic mapping from synthetic segment to offer.
- `thompson_sampling`: contextual Beta-Bernoulli exploration by synthetic segment.
- `nilos_ucb`: contextual normalized optimistic UCB proxy with confidence bonus.

## Delayed Rewards

Delayed reward files are generated separately in
`data/synthetic_enrichment/delayed_rewards.csv`. Offline evaluation treats the
reward probability as known only for simulation; production promotion would wait
for observed rewards or use an approval gate.

## Golden Set

Golden set written to `{golden_path}` with context, expected action, expected
reward probability, justification and acceptance criteria.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=Path("data/processed/bank_marketing_processed.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/policy_metrics.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/offline-evaluation.md"))
    parser.add_argument("--golden", type=Path, default=Path("data/golden_set/evaluation_cases.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    run_policy_evaluation(args.processed, args.metrics, args.report, args.golden, args.seed)


if __name__ == "__main__":
    main()


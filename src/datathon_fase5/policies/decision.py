"""Decision contract and audit logging."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from datathon_fase5.data.enrichment import customer_segment
from datathon_fase5.policies.bandit import (
    OfferPolicy,
    ThompsonSamplingPolicy,
)

POLICY_VERSION = "thompson-sampling-v1"

DEFAULT_THOMPSON_STATE_PATH = (
    Path(__file__).resolve().parents[3]
    / "artifacts"
    / "thompson_policy_state.json"
)


def load_thompson_policy(
    state_path: Path | None = None,
) -> ThompsonSamplingPolicy:
    """Load a learned Thompson Sampling posterior from a persisted artifact."""
    resolved_path = state_path or Path(
        os.getenv(
            "THOMPSON_POLICY_STATE_PATH",
            str(DEFAULT_THOMPSON_STATE_PATH),
        )
    )

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Learned Thompson policy state not found: {resolved_path}"
        )

    state = json.loads(resolved_path.read_text(encoding="utf-8"))

    if state.get("policy") != "thompson_sampling":
        raise ValueError(
            f"Unexpected policy state: {state.get('policy')}"
        )

    policy = ThompsonSamplingPolicy(seed=int(state.get("seed", 42)))

    policy.alpha = {
        str(segment): {
            str(offer_id): float(value)
            for offer_id, value in offers.items()
        }
        for segment, offers in state["alpha"].items()
    }

    policy.beta = {
        str(segment): {
            str(offer_id): float(value)
            for offer_id, value in offers.items()
        }
        for segment, offers in state["beta"].items()
    }

    return policy


def reason_codes(context: pd.Series, offer_id: str) -> list[str]:
    """Build human-readable reason codes for auditability."""
    segment = customer_segment(context)

    reasons = [
        f"segment={segment}",
        f"offer={offer_id}",
    ]

    if context.get("contact", "unknown") != "unknown":
        reasons.append(
            f"preferred_channel={context.get('contact')}"
        )

    if int(context.get("previous", 0)) > 0:
        reasons.append("has_previous_campaign_history")

    if context.get("loan") == "yes":
        reasons.append("loan_flag_requires_suitability_review")

    return reasons


def posterior_mean_reward(
    policy: OfferPolicy,
    context: pd.Series,
    offer_id: str,
) -> float | None:
    """Return the learned Beta posterior mean for a Thompson decision."""
    if not isinstance(policy, ThompsonSamplingPolicy):
        return None

    segment = customer_segment(context)

    alpha = float(policy.alpha[segment][offer_id])
    beta = float(policy.beta[segment][offer_id])

    return round(alpha / (alpha + beta), 4)


def decide_offer(
    context: dict[str, Any],
    policy: OfferPolicy | None = None,
    policy_version: str = POLICY_VERSION,
) -> dict[str, Any]:
    """Return one auditable offer decision."""
    row = pd.Series(context)

    selected_policy = policy or load_thompson_policy()

    offer_id = selected_policy.select(row)

    return {
        "offer_id": offer_id,
        "policy": selected_policy.name,
        "policy_version": policy_version,
        "posterior_mean_reward": posterior_mean_reward(
            selected_policy,
            row,
            offer_id,
        ),
        "reason_codes": reason_codes(row, offer_id),
        "requires_human_approval": offer_id
        in {"term_deposit_bonus", "advisor_callback"},
    }


def append_decision_log(
    decision: dict[str, Any],
    context: dict[str, Any],
    log_path: Path = Path("artifacts/decision_log.jsonl"),
) -> Path:
    """Append one auditable decision log entry."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "logged_at": datetime.now(UTC).isoformat(),
        "decision": decision,
        "context_ref": context.get(
            "customer_ref",
            "unknown",
        ),
    }

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")

    return log_path
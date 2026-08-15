"""Deterministic baseline and bandit policies for adaptive offers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from datathon_fase5.data.enrichment import OFFER_CATALOG, customer_segment, reward_probability

OFFER_IDS: tuple[str, ...] = tuple(str(offer["offer_id"]) for offer in OFFER_CATALOG)
SEGMENT_DEFAULTS = {
    "cellular_ready": "term_deposit_standard",
    "prior_success": "term_deposit_bonus",
    "low_confidence": "education_content",
    "needs_guidance": "advisor_callback",
}
SEGMENTS: tuple[str, ...] = tuple(SEGMENT_DEFAULTS)


class OfferPolicy(Protocol):
    name: str

    def select(self, context: pd.Series) -> str:
        """Select an offer id for a context."""

    def update(self, offer_id: str, reward: int) -> None:
        """Update policy state from observed reward."""


@dataclass
class FixedBaselinePolicy:
    """Simple deterministic baseline with one default offer for every context."""

    name: str = "static_baseline"
    offer_id: str = "term_deposit_standard"

    def select(self, context: pd.Series) -> str:
        return self.offer_id

    def update(self, offer_id: str, reward: int) -> None:
        return None


@dataclass
class SegmentBaselinePolicy:
    """Deterministic policy mapping synthetic segment to offer."""

    name: str = "segment_baseline"

    def select(self, context: pd.Series) -> str:
        return SEGMENT_DEFAULTS[customer_segment(context)]

    def update(self, offer_id: str, reward: int) -> None:
        return None


@dataclass
class ThompsonSamplingPolicy:
    """Contextual Beta-Bernoulli Thompson Sampling over segment/offer arms."""

    seed: int = 42
    name: str = "thompson_sampling"
    alpha: dict[str, dict[str, float]] = field(
        default_factory=lambda: {segment: dict.fromkeys(OFFER_IDS, 1.0) for segment in SEGMENTS}
    )
    beta: dict[str, dict[str, float]] = field(
        default_factory=lambda: {segment: dict.fromkeys(OFFER_IDS, 1.0) for segment in SEGMENTS}
    )
    _last_segment: str = field(default="needs_guidance", init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def select(self, context: pd.Series) -> str:
        segment = customer_segment(context)
        self._last_segment = segment
        samples = {
            offer_id: self._rng.beta(self.alpha[segment][offer_id], self.beta[segment][offer_id])
            for offer_id in OFFER_IDS
        }
        return max(samples, key=lambda offer_id: samples[offer_id])

    def update(self, offer_id: str, reward: int) -> None:
        self.alpha[self._last_segment][offer_id] += reward
        self.beta[self._last_segment][offer_id] += 1 - reward


@dataclass
class NilosUCBPolicy:
    """Contextual normalized optimistic UCB policy used as Nilos-UCB proxy.

    For each synthetic segment, the policy scores each arm as empirical mean
    plus an uncertainty bonus. Each segment/arm pair is explored once before
    UCB scoring starts.
    """

    confidence: float = 1.15
    name: str = "nilos_ucb"
    counts: dict[str, dict[str, int]] = field(
        default_factory=lambda: {segment: dict.fromkeys(OFFER_IDS, 0) for segment in SEGMENTS}
    )
    rewards: dict[str, dict[str, float]] = field(
        default_factory=lambda: {segment: dict.fromkeys(OFFER_IDS, 0.0) for segment in SEGMENTS}
    )
    steps: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SEGMENTS, 0))
    _last_segment: str = field(default="needs_guidance", init=False)

    def select(self, context: pd.Series) -> str:
        segment = customer_segment(context)
        self._last_segment = segment
        for offer_id in OFFER_IDS:
            if self.counts[segment][offer_id] == 0:
                return offer_id
        total = max(self.steps[segment], 1)
        scores = {}
        for offer_id in OFFER_IDS:
            mean = self.rewards[segment][offer_id] / self.counts[segment][offer_id]
            bonus = self.confidence * math.sqrt(math.log(total + 1) / self.counts[segment][offer_id])
            scores[offer_id] = mean + bonus
        return max(scores, key=lambda offer_id: scores[offer_id])

    def update(self, offer_id: str, reward: int) -> None:
        self.steps[self._last_segment] += 1
        self.counts[self._last_segment][offer_id] += 1
        self.rewards[self._last_segment][offer_id] += reward


def best_offer_for_context(context: pd.Series) -> tuple[str, float]:
    """Return the synthetic oracle arm and probability."""
    probabilities = {offer_id: reward_probability(context, offer_id) for offer_id in OFFER_IDS}
    best_offer = max(probabilities, key=lambda offer_id: probabilities[offer_id])
    return best_offer, probabilities[best_offer]


def simulate_policy(
    policy: OfferPolicy,
    contexts: pd.DataFrame,
    seed: int = 42,
) -> dict[str, float | str]:
    """Run offline simulation against the synthetic reward environment."""
    rng = np.random.default_rng(seed)
    rewards = 0
    regret = 0.0
    selections: list[str] = []

    for _, context in contexts.iterrows():
        offer_id = policy.select(context)
        probability = reward_probability(context, offer_id)
        reward = int(rng.random() < probability)
        _, oracle_probability = best_offer_for_context(context)
        regret += oracle_probability - probability
        rewards += reward
        selections.append(offer_id)
        policy.update(offer_id, reward)

    selection_counts = pd.Series(selections).value_counts(normalize=True)
    exploration_rate = 1.0 - float(selection_counts.max())
    return {
        "policy": policy.name,
        "impressions": float(len(contexts)),
        "total_reward": float(rewards),
        "conversion_rate": float(rewards / len(contexts)),
        "cumulative_regret": float(regret),
        "exploration_rate": exploration_rate,
    }

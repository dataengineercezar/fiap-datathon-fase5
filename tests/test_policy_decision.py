from __future__ import annotations

import json

import pandas as pd

from datathon_fase5.data.enrichment import generate_enrichment, offer_catalog_dataframe
from datathon_fase5.data.kaggle_bank_marketing import process_bank_marketing
from datathon_fase5.evaluation.offline_policy_eval import run_policy_evaluation
from datathon_fase5.policies.bandit import (
    SegmentBaselinePolicy,
    ThompsonSamplingPolicy,
    simulate_policy,
)
from datathon_fase5.policies.decision import append_decision_log, decide_offer


def test_enrichment_outputs_required_files(tmp_path) -> None:
    processed = process_bank_marketing(output_path=tmp_path / "processed.csv", metadata_path=tmp_path / "meta.json")
    paths = generate_enrichment(processed["processed"], tmp_path / "synthetic", tmp_path / "reports", rows=40)
    assert paths["offer_catalog"].exists()
    assert paths["offer_events"].exists()
    assert paths["delayed_rewards"].exists()
    assert len(offer_catalog_dataframe()) >= 3


def test_bandit_simulation_returns_metrics(tmp_path) -> None:
    processed = process_bank_marketing(output_path=tmp_path / "processed.csv", metadata_path=tmp_path / "meta.json")
    contexts = pd.read_csv(processed["processed"]).head(60)
    metrics = simulate_policy(ThompsonSamplingPolicy(seed=7), contexts, seed=7)
    assert metrics["policy"] == "thompson_sampling"
    assert float(metrics["impressions"]) == 60.0


def test_offline_policy_eval_writes_metrics_and_golden_set(tmp_path) -> None:
    processed = process_bank_marketing(output_path=tmp_path / "processed.csv", metadata_path=tmp_path / "meta.json")
    metrics = run_policy_evaluation(
        processed["processed"],
        tmp_path / "policy_metrics.json",
        tmp_path / "offline.md",
        tmp_path / "evaluation_cases.jsonl",
    )
    assert "segment_baseline" in metrics
    assert (tmp_path / "evaluation_cases.jsonl").exists()


def test_decision_contains_audit_fields(tmp_path) -> None:
    context = {
        "customer_ref": "BM-TEST",
        "balance": 4000,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "previous": 1,
        "poutcome": "success",
    }
    decision = decide_offer(context, SegmentBaselinePolicy())
    log_path = append_decision_log(decision, context, tmp_path / "decision_log.jsonl")
    assert decision["offer_id"] in decision["reason_codes"][1]
    assert log_path.exists()
    assert json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])["context_ref"] == "BM-TEST"

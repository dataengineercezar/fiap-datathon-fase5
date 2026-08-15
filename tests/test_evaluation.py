from __future__ import annotations

import json

from datathon_fase5.evaluation.llm_judge import deterministic_judge
from datathon_fase5.evaluation.ragas_eval import evaluate_rag_pipeline


def test_deterministic_judge_scores_term_coverage() -> None:
    scores = deterministic_judge("A solucao usa MLflow e drift PSI.", ["mlflow", "drift"])
    assert len(scores) == 3
    assert scores[0].score == 1.0


def test_deterministic_judge_handles_missing_terms() -> None:
    scores = deterministic_judge("Resposta qualquer.", [])
    assert scores[0].score == 0.0


def test_evaluate_rag_pipeline_fallback(tmp_path) -> None:
    golden_set = tmp_path / "golden_set.json"
    golden_set.write_text(
        json.dumps(
            [
                {
                    "query": "metricas",
                    "expected_answer": "metricas de negocio",
                    "contexts": ["metricas de negocio"],
                }
            ]
        ),
        encoding="utf-8",
    )

    def rag_fn(_: str) -> tuple[str, list[str]]:
        return "metricas de negocio respondidas", ["metricas de negocio"]

    metrics = evaluate_rag_pipeline(golden_set, rag_fn)
    assert metrics["context_hit_rate"] == 1.0


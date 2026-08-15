"""LLM-as-judge contract with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JudgeScore:
    criterion: str
    score: float
    rationale: str


def deterministic_judge(answer: str, expected_terms: list[str]) -> list[JudgeScore]:
    """Score an answer by expected term coverage.

    Replace or augment this with an LLM judge once the golden set and provider
    are defined.
    """
    normalized_answer = answer.lower()
    if not expected_terms:
        return [JudgeScore("business_relevance", 0.0, "Sem termos esperados configurados.")]
    covered = [term for term in expected_terms if term.lower() in normalized_answer]
    score = len(covered) / len(expected_terms)
    return [
        JudgeScore("faithfulness_proxy", score, "Cobertura de termos esperados."),
        JudgeScore("business_relevance", score, "Proxy inicial ate criterio de negocio ser fechado."),
        JudgeScore("safety", 1.0, "Sem violacao detectada no juiz deterministico."),
    ]


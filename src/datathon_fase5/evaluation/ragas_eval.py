"""RAG evaluation entry points."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


def evaluate_rag_pipeline(
    golden_set_path: Path,
    rag_fn: Callable[[str], tuple[str, list[str]]],
) -> dict[str, float]:
    """Evaluate a RAG pipeline.

    If RAGAS is installed, this function can be extended to call the official
    metrics. The fallback computes basic context hit rate for CI smoke tests.
    """
    golden_set: list[dict[str, Any]] = json.loads(golden_set_path.read_text(encoding="utf-8"))
    if not golden_set:
        raise ValueError("Golden set is empty")

    context_hits = 0
    answer_hits = 0
    for item in golden_set:
        answer, contexts = rag_fn(str(item["query"]))
        if contexts:
            context_hits += 1
        expected_answer = str(item.get("expected_answer", "")).lower()
        if expected_answer and any(term in answer.lower() for term in expected_answer.split()[:5]):
            answer_hits += 1

    total = len(golden_set)
    return {
        "context_hit_rate": context_hits / total,
        "answer_term_hit_rate": answer_hits / total,
    }


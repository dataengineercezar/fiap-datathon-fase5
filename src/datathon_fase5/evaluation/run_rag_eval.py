"""CLI runner for RAG evaluation artifacts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from datathon_fase5.agent.rag_pipeline import build_rag_from_directory
from datathon_fase5.evaluation.ragas_eval import evaluate_rag_pipeline

logger = logging.getLogger(__name__)


def run_rag_evaluation(
    knowledge_dir: Path = Path("data/knowledge_base"),
    golden_set_path: Path = Path("data/golden_set/golden_set.json"),
    output_path: Path = Path("artifacts/rag_metrics.json"),
) -> dict[str, float]:
    """Evaluate local RAG pipeline and persist metrics."""
    rag = build_rag_from_directory(knowledge_dir)
    metrics = evaluate_rag_pipeline(golden_set_path, rag.answer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("RAG metrics written to %s", output_path)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knowledge-dir", type=Path, default=Path("data/knowledge_base"))
    parser.add_argument("--golden-set", type=Path, default=Path("data/golden_set/golden_set.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rag_metrics.json"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    run_rag_evaluation(args.knowledge_dir, args.golden_set, args.output)


if __name__ == "__main__":
    main()


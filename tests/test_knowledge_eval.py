from __future__ import annotations

from datathon_fase5.agent.rag_pipeline import (
    build_rag_from_directory,
    load_documents_from_directory,
)
from datathon_fase5.data.knowledge import write_demo_knowledge_base
from datathon_fase5.evaluation.run_rag_eval import run_rag_evaluation


def test_write_demo_knowledge_base_creates_golden_set(tmp_path) -> None:
    paths = write_demo_knowledge_base(tmp_path / "kb", tmp_path / "golden.json")
    assert paths["golden_set"].exists()
    assert len(load_documents_from_directory(paths["knowledge_dir"])) == 5


def test_run_rag_evaluation_writes_metrics(tmp_path) -> None:
    paths = write_demo_knowledge_base(tmp_path / "kb", tmp_path / "golden.json")
    metrics_path = tmp_path / "rag_metrics.json"
    metrics = run_rag_evaluation(paths["knowledge_dir"], paths["golden_set"], metrics_path)
    assert metrics_path.exists()
    assert metrics["context_hit_rate"] > 0.5


def test_build_rag_from_directory_answers(tmp_path) -> None:
    paths = write_demo_knowledge_base(tmp_path / "kb", tmp_path / "golden.json")
    rag = build_rag_from_directory(paths["knowledge_dir"])
    answer, contexts = rag.answer("drift retraining PSI")
    assert contexts
    assert "PSI" in answer

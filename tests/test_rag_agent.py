from __future__ import annotations

from datathon_fase5.agent.rag_pipeline import Document, SimpleRagPipeline
from datathon_fase5.agent.react_agent import create_datathon_agent
from datathon_fase5.agent.tools import build_default_tools


def test_simple_rag_retrieves_context() -> None:
    pipeline = SimpleRagPipeline([Document("1", "baseline mlflow metricas negocio")])
    answer, contexts = pipeline.answer("metricas baseline")
    assert contexts
    assert "baseline" in answer


def test_agent_uses_tool_with_guardrails() -> None:
    pipeline = SimpleRagPipeline([Document("1", "drift psi monitoramento")])
    agent = create_datathon_agent(build_default_tools(pipeline))
    answer = agent.run("retrieve_context drift")
    assert "drift" in answer.lower()


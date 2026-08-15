"""Tool definitions for the Datathon agent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from datathon_fase5.agent.rag_pipeline import SimpleRagPipeline


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    function: Callable[[str], str]


def build_default_tools(rag_pipeline: SimpleRagPipeline | None = None) -> list[ToolSpec]:
    pipeline = rag_pipeline or SimpleRagPipeline()

    def retrieve_context(query: str) -> str:
        answer, contexts = pipeline.answer(query)
        return answer if contexts else "Sem contexto recuperado."

    def explain_metrics(_: str) -> str:
        return "Metricas alvo: qualidade RAG, latencia, erro, drift, seguranca e impacto de negocio."

    def health_check(_: str) -> str:
        return "API, tracking, avaliacao e monitoramento devem estar verdes antes do demo day."

    return [
        ToolSpec("retrieve_context", "Busca contexto no RAG.", retrieve_context),
        ToolSpec("explain_metrics", "Explica metricas tecnicas e de negocio.", explain_metrics),
        ToolSpec("health_check", "Resume saude operacional da solucao.", health_check),
    ]


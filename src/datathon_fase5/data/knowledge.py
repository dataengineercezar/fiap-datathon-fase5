"""Demo knowledge base and golden set generation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

POLICIES = {
    "offer_policy.md": """# Offer Policy

Ofertas financeiras devem ser apresentadas apenas para clientes elegiveis, com
mensagens claras, suitability revisada e decisao sensivel com humano no loop. O
objetivo de negocio e aumentar conversao responsavel sem pressionar clientes.
""",
    "bandit_policy.md": """# Bandit Policy

A plataforma compara baseline deterministico, Thompson Sampling e Nilos-UCB.
Metricas obrigatorias incluem recompensa total, taxa de conversao, regret,
exploracao e distribuicao de exposicao entre segmentos sinteticos.
""",
    "governance_policy.md": """# Governance Policy

Toda politica deve registrar parametros, metricas, artefatos, versao dos dados,
git_sha, owner, nivel de risco, approval gate, rollback e evidencias de fairness
de exposicao no Model Card.
""",
    "security_policy.md": """# Security Policy

O agente usa guardrails contra prompt injection, mascaramento de PII e escopo
de ferramentas limitado. Ele pode explicar decisoes e recuperar politicas, mas
nao pode aprovar oferta sensivel sem revisao humana.
""",
    "monitoring_policy.md": """# Monitoring Policy

A solucao monitora latencia, taxa de erro, drift PSI, recompensas atrasadas,
regret e qualidade do RAG. PSI acima de 0.10 gera alerta; PSI acima de 0.20
aciona avaliacao de nova politica.
""",
}

GOLDEN_SET: list[dict[str, Any]] = [
    {
        "query": "Quando o drift deve acionar retraining?",
        "expected_answer": "PSI acima de 0.20 aciona avaliacao de nova politica.",
        "contexts": ["monitoring_policy.md"],
    },
    {
        "query": "Qual metrica gera alerta de drift?",
        "expected_answer": "PSI acima de 0.10 gera alerta.",
        "contexts": ["monitoring_policy.md"],
    },
    {
        "query": "Qual e o objetivo de negocio da plataforma?",
        "expected_answer": "Aumentar conversao responsavel sem pressionar clientes.",
        "contexts": ["offer_policy.md"],
    },
    {
        "query": "Quais politicas sao comparadas na avaliacao offline?",
        "expected_answer": "Baseline deterministico, Thompson Sampling e Nilos-UCB.",
        "contexts": ["bandit_policy.md"],
    },
    {
        "query": "Quais metadados devem ser registrados no modelo?",
        "expected_answer": "Parametros, metricas, artefatos, versao dos dados, git_sha, owner e approval gate.",
        "contexts": ["governance_policy.md"],
    },
    {
        "query": "Onde entram fairness e exposicao entre segmentos?",
        "expected_answer": "Devem ser documentados como fairness de exposicao no Model Card.",
        "contexts": ["governance_policy.md"],
    },
    {
        "query": "Como o agente reduz prompt injection?",
        "expected_answer": "Usa guardrails contra prompt injection.",
        "contexts": ["security_policy.md"],
    },
    {
        "query": "O agente pode aprovar oferta sensivel sozinho?",
        "expected_answer": "Nao pode aprovar oferta sensivel sem revisao humana.",
        "contexts": ["security_policy.md"],
    },
    {
        "query": "Quais sinais operacionais sao monitorados?",
        "expected_answer": "Latencia, taxa de erro, drift PSI, recompensas atrasadas, regret e qualidade do RAG.",
        "contexts": ["monitoring_policy.md"],
    },
    {
        "query": "O que limita a autonomia do agente?",
        "expected_answer": "Escopo de ferramentas limitado.",
        "contexts": ["security_policy.md"],
    },
    {
        "query": "Quem deve ser identificado na governanca do modelo?",
        "expected_answer": "Owner e nivel de risco.",
        "contexts": ["governance_policy.md"],
    },
    {
        "query": "Que evidencias entram no Model Card?",
        "expected_answer": "Metricas, dados, owner, riscos, rollback, approval gate e fairness.",
        "contexts": ["governance_policy.md"],
    },
    {
        "query": "Qual threshold de PSI indica warning?",
        "expected_answer": "PSI maior que 0.10.",
        "contexts": ["monitoring_policy.md"],
    },
    {
        "query": "Qual threshold de PSI indica retraining?",
        "expected_answer": "PSI maior que 0.20.",
        "contexts": ["monitoring_policy.md"],
    },
    {
        "query": "Por que separar enriquecimento sintetico da base Kaggle?",
        "expected_answer": "Para preservar a fonte factual e documentar hipoteses sinteticas separadamente.",
        "contexts": ["governance_policy.md"],
    },
    {
        "query": "O que deve acontecer antes da demo final?",
        "expected_answer": "Cenarios adversariais precisam ser testados.",
        "contexts": ["security_policy.md"],
    },
    {
        "query": "Qual metrica mede perda contra a melhor oferta sintetica?",
        "expected_answer": "Regret mede perda contra a melhor oferta sintetica.",
        "contexts": ["bandit_policy.md"],
    },
    {
        "query": "Qual metrica mede diversidade de selecao de bracos?",
        "expected_answer": "Exploracao mede diversidade de selecao de bracos.",
        "contexts": ["bandit_policy.md"],
    },
    {
        "query": "Qual e a finalidade do monitoramento de qualidade RAG?",
        "expected_answer": "Acompanhar qualidade das respostas e contextos recuperados.",
        "contexts": ["monitoring_policy.md"],
    },
    {
        "query": "Por que registrar versao dos dados?",
        "expected_answer": "Para rastreabilidade entre dados, modelo e metricas.",
        "contexts": ["governance_policy.md"],
    },
    {
        "query": "Que decisoes exigem humano no loop?",
        "expected_answer": "Decisoes sensiveis e ofertas com suitability relevante exigem humano no loop.",
        "contexts": ["offer_policy.md"],
    },
    {
        "query": "Qual trade-off de negocio da politica adaptativa?",
        "expected_answer": "Aumentar conversao responsavel sem pressionar clientes.",
        "contexts": ["offer_policy.md"],
    },
]


def write_demo_knowledge_base(
    knowledge_dir: Path = Path("data/knowledge_base"),
    golden_set_path: Path = Path("data/golden_set/golden_set.json"),
) -> dict[str, Path]:
    """Write demo knowledge base documents and an at-least-20-item golden set."""
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    golden_set_path.parent.mkdir(parents=True, exist_ok=True)
    for stale_policy in knowledge_dir.glob("*.md"):
        stale_policy.unlink()
    for filename, content in POLICIES.items():
        (knowledge_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")
    golden_set_path.write_text(json.dumps(GOLDEN_SET, indent=2), encoding="utf-8")
    logger.info("Knowledge base written to %s", knowledge_dir)
    return {"knowledge_dir": knowledge_dir, "golden_set": golden_set_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knowledge-dir", type=Path, default=Path("data/knowledge_base"))
    parser.add_argument("--golden-set", type=Path, default=Path("data/golden_set/golden_set.json"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    write_demo_knowledge_base(args.knowledge_dir, args.golden_set)


if __name__ == "__main__":
    main()

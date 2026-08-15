# Pitch Outline

## Abertura

- Decidir proxima melhor oferta em canais digitais exige aprender rapido sem
  sacrificar responsabilidade.
- A solucao mostra uma esteira completa de MLOps/LLMOps, nao um sistema bancario
  pronto para producao.

## Demonstracao

- Rodar `/health` e `/decision`.
- Mostrar reason codes, `policy_version` e `requires_human_approval`.
- Perguntar ao RAG: "Quando PSI aciona nova politica?"
- Abrir `reports/offline-evaluation.md` e `docs/architecture-azure.md`.

## Evidencias

- Fonte Kaggle e vazamento documentado.
- Golden set de politica com 20 casos.
- MLflow local com baseline de propensao.
- CI com lint, tipos, seguranca e testes.

## Riscos e Governanca

- Reward hacking, manipulacao de contexto, abuso do assistente e violacao de
  suitability.
- Guardrails, audit log, approval gate, rollback e revisao humana.

## FinOps

- Demo barata com Container Apps e runs sob demanda.
- Escala futura separa API, filas, registry, logs e pipelines.
- Reducao de custo desligando compute de treino e mantendo storage/registry.

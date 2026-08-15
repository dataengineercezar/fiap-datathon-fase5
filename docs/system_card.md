# System Card

## Sistema

Plataforma demonstravel de experimentacao adaptativa para ofertas financeiras
no Datathon 7-MLET. O sistema ingere Bank Marketing, remove vazamento temporal,
gera uma camada sintetica de ofertas/recompensas, compara politicas, expoe uma
API auditavel e usa RAG para recuperar politicas internas sinteticas.

## Fluxo de Decisao

1. `kaggle_bank_marketing` processa a base factual e cria splits de monitoramento.
2. `enrichment` gera catalogo de ofertas, impressoes e delayed rewards.
3. `offline_policy_eval` compara baseline estatico, baseline por segmento,
   Thompson Sampling e Nilos-UCB.
4. `/decision` recebe contexto, seleciona oferta, devolve reason codes e grava log.
5. O assistente RAG responde sobre politicas, governanca, seguranca e monitoramento.

## Componentes

- Dados e pipeline: `dvc.yaml`, `data/kaggle/README.md`, `src/datathon_fase5/data`.
- Politicas adaptativas: `src/datathon_fase5/policies`.
- Treino/MLflow: `src/datathon_fase5/models/train.py`.
- Serving: FastAPI em `src/datathon_fase5/serving/app.py`.
- RAG/agente: `src/datathon_fase5/agent`.
- Observabilidade: endpoint Prometheus, PSI drift e logs JSONL de decisao.
- Governanca: Model Card, LGPD, OWASP, red-team e approval gate.

## Guardrails

- Mascaramento de PII em outputs.
- Bloqueio de prompt injection simples.
- Escopo limitado de tools do agente.
- Sem aprovacao automatica de oferta sensivel.
- Dados reais, credenciais e modelos grandes fora do Git.

## Riscos

- Reward hacking por otimizacao de proxy sintetico.
- Manipulacao de contexto de entrada.
- Interpretacao indevida da oferta como aconselhamento financeiro.
- Vies de exposicao entre segmentos sinteticos.
- Drift de perfil, canal ou taxa de recompensa.

## Evidencias Locais

- RAG: `context_hit_rate` 0.909 e `answer_term_hit_rate` 1.000.
- Drift: status `ok` no split local Bank Marketing.
- Policy eval: Thompson Sampling supera baseline estatico, mas o baseline por
  segmento atua como controle forte da simulacao.
- Quality gates: pytest, ruff, mypy e bandit devem passar antes de release.

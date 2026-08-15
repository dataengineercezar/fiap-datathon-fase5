# Arquitetura

## Visao

A solucao e uma plataforma MLOps/LLMOps pequena, reproduzivel e alinhada ao
Datathon 7-MLET:

1. Base Kaggle Bank Marketing entra em `data/kaggle/`.
2. Processamento remove `duration`, cria `converted` e gera metadados.
3. Enriquecimento sintetico cria ofertas, impressoes e recompensas atrasadas.
4. Avaliacao offline compara baseline estatico, baseline por segmento,
   Thompson Sampling e Nilos-UCB.
5. Baseline de propensao e treinado e rastreado no MLflow.
6. FastAPI expoe predicao, decisao auditavel, RAG e metricas Prometheus.
7. Drift PSI, RAG evaluation, red-team, LGPD e cards fecham governanca.

## Vertical Slice Atual

- `make kaggle`: processa Bank Marketing ou fallback local compativel.
- `make enrichment`: gera `offer_catalog`, `offer_events` e `delayed_rewards`.
- `make knowledge`: recria politicas sinteticas e golden set RAG.
- `make eda`: gera EDA em `docs/eda_report.md`.
- `make train`: treina baseline sklearn e registra no MLflow local.
- `make policy-eval`: compara politicas e gera golden set de decisao.
- `make evaluate`: avalia o RAG.
- `make drift`: calcula PSI entre splits de referencia e atual.

## Nivel 3 Esperado

Evidencias para a banca:

- Dataset rastreavel com fonte Kaggle, licenca, target e vazamento documentado.
- Pipeline reproduzivel por comandos e DVC.
- Testes unitarios e de contrato cobrindo dados, politica, API, RAG e seguranca.
- MLflow com parametros, metricas, tags, artefatos e versao de dados.
- API demonstravel com reason codes, policy version e log auditavel.
- Arquitetura-alvo Azure com observabilidade, Key Vault e approval gate.
- Model Card, System Card, LGPD, OWASP e red-team atualizados.

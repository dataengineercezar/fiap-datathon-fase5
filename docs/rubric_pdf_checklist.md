# Checklist da Rubrica do PDF

## Etapa 0 - Organizacao

- [x] Projeto organizado em `datathon_fase5/`.
- [x] `README.md` com problema, base, execucao, nuvem e limitacoes.
- [x] `pyproject.toml` e `requirements.txt`.
- [x] `LICENSE`.
- [ ] Criar repositorio publico `datathon-7mlet-grupo-XX`.
- [ ] Fazer commits com historico minimo.

## Etapa 1 - Base Kaggle e EDA

- [x] Link Kaggle no README.
- [x] Tratamento remove `duration`.
- [x] Notebook `notebooks/01_eda.ipynb`.
- [x] Relatorio `docs/eda_report.md`.
- [ ] Baixar CSV Kaggle real se houver credenciais/tempo.

## Etapa 2 - Preparacao da Base

- [x] Target `converted` pronto.
- [x] Features de cliente/campanha preparadas.
- [x] Fallback compativel com Bank Marketing para reproducibilidade.

## Etapa 3 - Baseline e Algoritmo Adaptativo

- [x] Baseline fixo `static_baseline`.
- [x] Thompson Sampling contextual.
- [x] Nilos-UCB contextual como comparacao extra.
- [x] Metricas mostram Thompson Sampling superando baseline fixo.

## Etapa 4 - Avaliacao e Casos de Teste

- [x] Metricas do modelo em `artifacts/metrics.json`.
- [x] Metricas de politica em `reports/offline-evaluation.md`.
- [x] 5 casos simplificados no README.
- [x] Golden set completo em `data/golden_set/evaluation_cases.jsonl`.

## Etapa 5 - Servico ou Interface

- [x] Script `demo_recommend.py`.
- [x] API FastAPI com endpoint `/decision`.
- [x] Testes de contrato em `tests/test_serving.py`.

## Etapa 6 - Arquitetura em Nuvem

- [x] Paragrafo de nuvem no README.
- [x] Arquitetura detalhada em `docs/architecture-azure.md`.
- [x] Equivalente AWS citado para cobrir a redacao do checklist do PDF.

## Etapa 7 - MLOps

- [x] MLflow local no treino.
- [x] Parametros, metricas e artefatos registrados.
- [x] DVC, testes, lint, mypy e Bandit.

## Etapa 8 - Demo Day

- [x] Roteiro em `docs/pitch_script_5min.md`.
- [x] Script de demo validado.
- [ ] Gravar video de ate 5 minutos.
- [ ] Subir link do video junto da entrega.

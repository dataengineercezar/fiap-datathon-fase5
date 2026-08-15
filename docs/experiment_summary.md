# Experiment Summary

Data: 2026-05-26

## Contexto

Execucao end-to-end alinhada ao Datathon 7-MLET: Bank Marketing como base
factual, enriquecimento sintetico de ofertas financeiras e avaliacao offline de
politicas adaptativas.

## Dados

- Dataset: `data/processed/bank_marketing_processed.csv`
- Linhas: 2500
- Target: `converted`
- Taxa positiva: 9.44%
- Vazamento removido: `duration`
- EDA: `docs/eda_report.md`

## Baseline de Propensao

| Metric | Value |
| --- | ---: |
| accuracy | 0.830 |
| precision | 0.087 |
| recall | 0.085 |
| f1 | 0.086 |
| roc_auc | 0.535 |

## Avaliacao de Politicas

| Policy | Conversion Rate | Total Reward | Cumulative Regret | Exploration Rate |
| --- | ---: | ---: | ---: | ---: |
| static_baseline | 0.0824 | 206 | 262.295 | 0.0000 |
| segment_baseline | 0.1924 | 481 | 0.000 | 0.4128 |
| thompson_sampling | 0.1736 | 434 | 40.485 | 0.4252 |
| nilos_ucb | 0.1328 | 332 | 131.750 | 0.5752 |

## RAG e Drift

- RAG `context_hit_rate`: 0.909
- RAG `answer_term_hit_rate`: 1.000
- Drift PSI: status geral `ok`

## Interpretacao

Thompson Sampling supera o baseline estatico e se aproxima do controle por
segmento. Nilos-UCB explora mais, com maior regret nesta semente. O baseline por
segmento e propositalmente forte porque espelha as hipoteses sinteticas de
suitability; no relatorio final ele deve ser apresentado como controle/upper
bound da simulacao, nao como prova de producao.

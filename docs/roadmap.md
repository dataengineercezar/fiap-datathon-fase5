# Roadmap

## Status Atual

Data: 2026-05-26

Projeto alinhado ao README oficial do professor:

- base Kaggle Bank Marketing documentada em `data/kaggle/README.md`;
- processamento sem `duration` e com target `converted`;
- enriquecimento sintetico com catalogo, eventos e delayed rewards;
- baseline estatico, baseline por segmento, Thompson Sampling e Nilos-UCB;
- golden set de politica com 20 casos JSONL;
- API `/decision` com reason codes, policy version e audit log;
- RAG com 5 documentos de politica e golden set proprio;
- Azure target architecture, Model Card, System Card, LGPD e red-team.

## Ate 07/06/2026

- Baixar a base Kaggle escolhida com credenciais do grupo.
- Confirmar licenca/versao no `data/kaggle/README.md`.
- Rodar `make kaggle enrichment eda train policy-eval evaluate drift`.
- Revisar EDA e dicionario de dados com a base real baixada.

## Ate 21/06/2026

- Refinar cenarios adversariais do golden set de politica.
- Melhorar analise de fairness de exposicao por segmento sintetico.
- Validar endpoint `/decision` com exemplos de negocio e erro.
- Fechar evidencias MLflow e DVC.

## Ate 05/07/2026

- Consolidar relatorio tecnico de ate 10 paginas.
- Produzir pitch e roteiro de demo ao vivo/gravada.
- Revisar arquitetura Azure, FinOps e plano de rollback.

## Ate 27/07/2026

- Congelar versao final.
- Rodar CI completo.
- Fazer ensaio do pitch com plano de contingencia.
- Publicar repositorio no padrao `datathon-7mlet-grupo-XX`.

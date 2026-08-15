# Ciclo de Vida MLOps

## Desenvolvimento

- Nova hipotese de oferta, canal ou mensagem entra como branch/PR.
- Catalogo e reward model sintetico sao atualizados em `data/enrichment.py`.
- `make kaggle enrichment policy-eval` deve gerar comparacao offline.
- Golden set precisa cobrir casos tipicos, bordas e cenario adversarial.

## Promocao

Uma politica so pode sair de experimento para demo/staging quando:

- `pytest`, `ruff`, `mypy` e `bandit` passam;
- metricas de recompensa, regret, exploracao e exposicao estao em `reports/`;
- Model Card e System Card foram revisados;
- humano responsavel aprovou suitability e rollback;
- versao de dados, git SHA e policy version foram registrados.

## Monitoramento

- Drift PSI: alerta acima de 0.10, avaliacao de nova politica acima de 0.20.
- Recompensa atrasada: comparar rewards pendentes por horizonte.
- API: latencia, erros, volume de decisoes e ofertas que exigem aprovacao humana.
- RAG: context hit rate, answer term hit rate e falhas de guardrail.

## Rollback

- Restaurar ultima `policy_version` aprovada.
- Invalidar experimento no MLflow/registry.
- Manter audit log da decisao revertida.
- Registrar incidente e acao corretiva no System Card.

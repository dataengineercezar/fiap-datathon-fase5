# Demo Script

Tempo alvo: 10 minutos.

1. Problema: canais digitais precisam escolher ofertas sem testes A/B longos.
2. Dados: Kaggle Bank Marketing, `duration` removida, target `converted`.
3. Enriquecimento: catalogo de ofertas, eventos e delayed rewards sinteticos.
4. Algoritmos: baseline estatico, baseline por segmento, Thompson Sampling e Nilos-UCB.
5. Evidencias: policy metrics, golden set JSONL, EDA, drift PSI e MLflow.
6. Demo API: chamada em `/decision`, reason codes, human approval e audit log.
7. Demo RAG: pergunta sobre PSI, suitability ou approval gate.
8. Governanca: LGPD, OWASP, red-team, Model Card e System Card.
9. Azure/FinOps: Container Apps, Azure ML, AI Search, OpenAI, Monitor e Key Vault.
10. Fechamento: limitacoes, proximos passos e plano de contingencia da demo.

Plano de contingencia: usar artefatos versionados em `reports/`, prints do
Swagger e JSONs gerados caso a execucao ao vivo falhe.

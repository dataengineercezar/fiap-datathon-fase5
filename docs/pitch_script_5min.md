# Roteiro de Pitch - 5 Minutos

## 0:00 - 0:40 Problema

"Nosso desafio e decidir qual oferta, mensagem ou proximo passo apresentar para
um cliente elegivel em canais digitais. Uma regra fixa desperdicaria trafego e
um teste A/B tradicional demoraria para reagir. Por isso modelamos o problema
como experimentacao adaptativa com multi-armed bandit."

## 0:40 - 1:20 Base e Tratamento

"Usamos a base Bank Marketing do Kaggle como referencia factual. O target
original `y` foi transformado em `converted`. Removemos `duration` porque ela so
existe depois do contato, entao causaria vazamento temporal."

Mostrar rapidamente `README.md` e `notebooks/01_eda.ipynb`.

## 1:20 - 2:15 Modelos

"Implementamos um baseline fixo, que sempre recomenda a mesma oferta, e uma
politica adaptativa com Thompson Sampling contextual. Tambem implementamos
Nilos-UCB como alternativa exploratoria."

Mostrar tabela do README:

- `static_baseline`: conversion rate 0.0824.
- `thompson_sampling`: conversion rate 0.1736.

## 2:15 - 3:10 Demo Funcionando

Rodar:

```powershell
python demo_recommend.py
```

Explicar o retorno:

- `offer_id`: oferta recomendada.
- `policy_version`: versao da politica.
- `estimated_reward_probability`: probabilidade simulada.
- `reason_codes`: explicabilidade.
- `requires_human_approval`: controle de suitability.

## 3:10 - 3:50 MLOps

"O projeto registra metricas no MLflow, possui pipeline DVC, testes
automatizados, lint, type check e security scan. Tambem temos drift PSI e logs
auditaveis de decisao."

Mostrar:

```powershell
python -m pytest tests -q
```

## 3:50 - 4:30 Nuvem

"Na arquitetura alvo, usamos Azure Data Lake para dados, Azure ML e MLflow para
experimentos, Container Apps para a API, Azure AI Search e Azure OpenAI para o
assistente, Monitor/Application Insights para observabilidade e Key Vault para
segredos."

Mostrar `docs/architecture-azure.md`.

## 4:30 - 5:00 Fechamento

"A solucao nao pretende ser um sistema bancario real. Ela demonstra o ciclo de
ponta a ponta pedido no datathon: dado rastreavel, modelo baseline, politica
adaptativa superior ao baseline fixo, recomendacao executavel, MLflow,
governanca e explicabilidade."

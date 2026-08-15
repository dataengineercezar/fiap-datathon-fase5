# Data Dictionary

## Fonte Kaggle

Base escolhida: Bank Marketing, conforme `data/kaggle/README.md`.

| Campo | Tipo | Uso |
| --- | --- | --- |
| `customer_ref` | string | Identificador tecnico sintetico para auditoria local |
| `age` | numeric | Contexto operacional de campanha |
| `job` | categorical | Perfil profissional declarado na base publica |
| `marital` | categorical | Estado civil na base publica |
| `education` | categorical | Escolaridade na base publica |
| `default` | categorical | Indicador historico de default na base publica |
| `balance` | numeric | Saldo historico da base publica |
| `housing` | categorical | Indicador de financiamento habitacional |
| `loan` | categorical | Indicador de emprestimo pessoal |
| `contact` | categorical | Canal de contato |
| `day` | numeric | Dia do ultimo contato |
| `month` | categorical | Mes do ultimo contato |
| `campaign` | numeric | Quantidade de contatos na campanha atual |
| `pdays` | numeric | Dias desde campanha anterior |
| `previous` | numeric | Quantidade de contatos anteriores |
| `poutcome` | categorical | Resultado da campanha anterior |
| `converted` | target | Conversao para deposito a prazo/proxy de resposta |

## Colunas Removidas

| Campo | Motivo |
| --- | --- |
| `duration` | Vazamento temporal/pos-contato; so e conhecida apos a ligacao |
| `y` ou `deposit` | Target original transformado para `converted` |

## Camada Sintetica

| Arquivo | Descricao |
| --- | --- |
| `offer_catalog.csv` | Bracos/ofertas sinteticas e suitability |
| `offer_events.csv` | Impressoes, contexto sintetico, oferta escolhida e probabilidade |
| `delayed_rewards.csv` | Recompensas observadas e atraso simulado |
| `evaluation_cases.jsonl` | Golden set de politica com contexto, acao esperada e criterio pass/fail |

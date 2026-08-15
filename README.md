# Datathon Fase 05 — Experimentação Adaptativa de Ofertas

Solução acadêmica de Machine Learning Engineering e MLOps para experimentação adaptativa de ofertas usando **Thompson Sampling**, com rastreabilidade em **MLflow**, serving via **FastAPI**, notebook executado e demonstração por script Python.

> Status da execução final: base Kaggle real processada, política Thompson Sampling validada, 38 testes automatizados aprovados e notebook executado sem erros.

---

## 1. Problema de negócio

Sistemas tradicionais de recomendação de ofertas costumam depender de regras fixas. Essas regras são simples de operar, porém não aprendem continuamente com o feedback observado.

Este projeto demonstra uma abordagem de **experimentação adaptativa**, na qual diferentes ofertas são tratadas como braços de uma política de decisão. O objetivo acadêmico é ilustrar como uma política adaptativa pode equilibrar exploração e aproveitamento do conhecimento acumulado, mantendo rastreabilidade, governança e possibilidade de aprovação humana.

A solução não representa uma política comercial real de instituição financeira e não deve ser interpretada como estimativa de impacto bancário em produção.

---

## 2. Solução

Fluxo principal:

```text
Bank Marketing - Kaggle
        ↓
Processamento e tratamento
        ↓
Target: y → converted
        ↓
Remoção de leakage: duration
        ↓
EDA
        ↓
Camada experimental de ofertas
        ↓
Baseline determinístico
        ↓
Thompson Sampling
        ↓
Avaliação offline
        ↓
Estado alpha/beta persistido
        ↓
MLflow
        ↓
FastAPI / Demo Python
        ↓
Monitoramento e governança
```

O algoritmo adaptativo principal defendido no Datathon é **Thompson Sampling** com distribuição Beta-Bernoulli por segmento operacional e oferta.

---

## 3. Dados

### Dataset factual

Foi utilizada a base **Bank Marketing** disponível no Kaggle:

`https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing`

Arquivo utilizado na execução final:

```text
data/kaggle/bank-additional-full.csv
```

Dimensão da base bruta:

```text
41.188 linhas
21 colunas
```

Target original:

```text
y
```

Transformação:

```text
yes → 1
no  → 0
```

Target final:

```text
converted
```

Distribuição observada:

```text
converted = 0 → 36.548
converted = 1 →  4.640
```

### Leakage

A coluna:

```text
duration
```

foi removida das features utilizadas na modelagem e na política.

`duration` representa informação conhecida após o contato e, portanto, não estaria disponível no instante da decisão. Seu uso produziria vazamento temporal.

A execução final registra no metadata:

```json
{
  "source_type": "kaggle-local",
  "target": "converted",
  "rows": 41188,
  "dropped_leakage_columns": ["duration"]
}
```

### Qualidade

A base apresentou:

```text
12 registros duplicados exatos
0 valores NaN
```

Algumas variáveis categóricas possuem o valor `unknown`. Esses valores foram preservados como categoria explícita, pois representam informação ausente na origem e não `NaN`.

### Variável `balance`

O arquivo `bank-additional-full.csv` **não possui a coluna `balance`**.

A implementação final não cria nem imputa artificialmente essa variável. A segmentação adaptativa utiliza somente atributos existentes e defensáveis do dataset real.

---

## 4. Dado factual × camada experimental

É importante distinguir duas camadas.

### Factual

São provenientes do Bank Marketing:

- atributos do contexto;
- histórico de campanha;
- canal de contato;
- resultado de campanhas anteriores;
- target `converted`.

### Sintética/experimental

O Bank Marketing não registra múltiplas ofertas concorrentes para cada cliente. Por isso, para demonstrar uma política multi-armed bandit, o projeto cria uma camada acadêmica com:

- catálogo de ofertas;
- braços da política;
- recompensa contrafactual por braço;
- eventos de experimentação.

Esses rewards **não representam resultado comercial observado em banco real**.

Eles são utilizados exclusivamente para simulação e validação da arquitetura de experimentação adaptativa.

---

## 5. Segmentação operacional

A política utiliza quatro segmentos derivados somente de atributos disponíveis na base real:

```text
cellular_ready
prior_success
low_confidence
needs_guidance
```

Distribuição observada na execução final:

```text
cellular_ready     17.393
needs_guidance     16.656
low_confidence      5.766
prior_success       1.373
```

Variáveis utilizadas para esta camada incluem principalmente:

```text
previous
poutcome
contact
campaign
```

Nenhum atributo protegido é necessário para a decisão.

---

## 6. Baseline oficial da rubrica

O baseline oficial é:

```text
static_baseline
```

Trata-se de uma política determinística extremamente simples:

```text
sempre selecionar a mesma oferta
```

Isso fornece uma referência objetiva para verificar se a política adaptativa agrega valor no ambiente experimental.

O projeto também mantém `segment_baseline` como **controle determinístico forte**, pois ele codifica conhecimento da segmentação experimental.

Ele não é o baseline oficial usado para atender à comparação principal da rubrica.

---

## 7. Thompson Sampling

O algoritmo adaptativo principal é **Thompson Sampling**.

Cada combinação:

```text
segmento × oferta
```

possui uma distribuição Beta:

```text
Beta(alpha, beta)
```

Os priors utilizados são:

```text
alpha = 1
beta  = 1
```

Para cada interação:

1. uma amostra é obtida de cada distribuição Beta;
2. a oferta com maior amostra é selecionada;
3. o ambiente retorna recompensa binária;
4. `alpha` é atualizado quando há sucesso;
5. `beta` é atualizado quando não há sucesso.

Assim, a política equilibra naturalmente:

```text
exploração × aproveitamento do conhecimento aprendido
```

O estado aprendido é persistido em:

```text
artifacts/thompson_policy_state.json
```

A demo e a API carregam esse estado. Portanto, não é criado um Thompson vazio a cada requisição.

---

## 8. Resultados finais

Execução final com:

```text
seed = 42
impressões = 41.188
```

| Política | Conversion rate | Total reward | Cumulative regret |
|---|---:|---:|---:|
| static_baseline | 13,9118% | 5.730 | 3.123,26 |
| segment_baseline | 21,5718% | 8.885 | 0,00 |
| Thompson Sampling | **21,3630%** | **8.799** | **79,215** |
| Nilos-UCB | 20,2826% | 8.354 | 537,59 |

Comparação oficial:

```text
Baseline oficial:     13,9118%
Thompson Sampling:    21,3630%
Ganho absoluto:       +7,45 pontos percentuais
Lift relativo:        +53,56%
```

Portanto:

```text
Thompson Sampling > static_baseline
```

O `segment_baseline` apresentou resultado ligeiramente superior ao Thompson porque incorpora diretamente uma heurística construída a partir da segmentação experimental. Ele é mantido de forma transparente como controle forte e não é usado para substituir o baseline oficial.

A métrica chamada `exploration_rate` no artefato histórico da implementação representa, na prática, dispersão das seleções entre braços. No MLflow final ela é registrada como:

```text
selection_dispersion
```

para evitar interpretação estatística incorreta.

---

## 9. Modelo supervisionado de propensão

Além da política adaptativa, o projeto mantém um modelo supervisionado de propensão.

Métricas da execução final:

```text
accuracy  = 0.845108
precision = 0.387160
recall    = 0.643319
f1        = 0.483401
roc_auc   = 0.810978
```

Essas métricas não são misturadas com a avaliação da política.

### Classificador

Avaliado por métricas como:

```text
ROC-AUC
F1
precision
recall
accuracy
```

### Política adaptativa

Avaliada principalmente por:

```text
conversion rate
total reward
cumulative regret
lift versus baseline
selection dispersion
```

---

## 10. Golden Set

O Golden Set final possui exatamente **5 casos**:

```text
data/golden_set/golden_set_final.json
```

Todos utilizam a mesma política Thompson Sampling persistida usada no serving.

Resumo:

| Caso | Segmento | Oferta | Aprovação humana |
|---|---|---|---|
| CASE-001 | cellular_ready | term_deposit_standard | Não |
| CASE-002 | prior_success | term_deposit_bonus | Sim |
| CASE-003 | low_confidence | education_content | Não |
| CASE-004 | needs_guidance | advisor_callback | Sim |
| CASE-005 | low_confidence | education_content | Não |

Cada decisão contém:

```text
offer_id
policy
policy_version
posterior_mean_reward
reason_codes
requires_human_approval
```

O `posterior_mean_reward` é calculado diretamente a partir da distribuição Beta aprendida:

```text
alpha / (alpha + beta)
```

Ele não é uma probabilidade comercial observada em produção.

---

## 11. Demo

### Script recomendado para o Demo Day

```powershell
python .\demo_recommend.py
```

Exemplo de saída:

```text
DATATHON FASE 05 - DEMO DE RECOMENDACAO ADAPTATIVA

Cliente tecnico : BM-DEMO-001
Politica        : thompson_sampling
Versao          : thompson-sampling-v1
Oferta          : term_deposit_bonus
Media posterior : 0.3703
Aprovacao humana: True
```

A saída inclui também os `reason_codes`.

---

## 12. FastAPI

Subir a API:

```powershell
uvicorn datathon_fase5.serving.app:create_app --factory
```

Se o pacote ainda não estiver instalado de forma editável:

```powershell
$env:PYTHONPATH = "$PWD\src"
uvicorn datathon_fase5.serving.app:create_app --factory
```

Endpoints principais:

```text
GET  /health
POST /decision
GET  /docs
GET  /metrics
POST /predict
POST /agent
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

O endpoint `/decision` carrega o estado Thompson persistido em:

```text
artifacts/thompson_policy_state.json
```

---

## 13. Notebook

Notebook principal:

```text
notebooks/01_eda.ipynb
```

O notebook entregue está **executado e com outputs persistidos**.

Validação final:

```text
12 células
6 células de código
6/6 executadas
10 outputs
0 erros
2 gráficos incorporados
```

Ele demonstra:

- origem Kaggle;
- 41.188 registros;
- target `converted`;
- exclusão de `duration`;
- distribuição do target;
- Baseline oficial × Thompson Sampling;
- lift de 53,56%;
- Golden Set final com 5 casos.

---

## 14. MLflow

A execução final possui rastreamento MLflow local.

Foram registrados separadamente:

### Modelo supervisionado

Parâmetros e métricas do classificador.

### Política adaptativa

Experimento:

```text
Datathon Fase 05 - Adaptive Policy
```

Run final:

```text
thompson-sampling-kaggle-final
```

Principais parâmetros:

```text
policy = thompson_sampling
policy_version = thompson-sampling-v1
seed = 42
prior_alpha = 1.0
prior_beta = 1.0
arms = 4
dataset_source = kaggle-local
rows = 41188
```

Principais métricas:

```text
baseline_conversion_rate
thompson_conversion_rate
lift_relative_pct
thompson_total_reward
thompson_cumulative_regret
selection_dispersion
```

Artefatos registrados:

```text
policy_metrics.json
thompson_policy_state.json
offline-evaluation.md
```

### Abrir MLflow no Windows

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
mlflow ui --backend-store-uri .\mlruns
```

Acessar:

```text
http://127.0.0.1:5000
```

---

## 15. Arquitetura AWS proposta

A implantação em nuvem proposta utiliza serviços AWS sem necessidade de provisionamento real para este Datathon.

```text
Kaggle / Fonte de dados
        ↓
Amazon S3
        ↓
Processamento / treinamento
SageMaker ou workloads Python/Spark
        ↓
MLflow
        ↓
Artefatos / container
Amazon ECR
        ↓
Serving
Amazon ECS / Fargate
        ↓
FastAPI
```

Componentes complementares:

```text
Amazon CloudWatch
→ logs, métricas e observabilidade

AWS Secrets Manager
→ segredos e configurações sensíveis

AWS IAM
→ princípio do menor privilégio

Amazon S3
→ datasets, artefatos e histórico
```

A documentação Azure existente em `docs/architecture-azure.md` é mantida apenas como referência complementar. A arquitetura AWS acima é a referência principal para aderência ao Datathon.

---

## 16. MLOps

O projeto demonstra os seguintes componentes:

```text
versionamento de código
pipeline reproduzível
testes automatizados
tracking de experimentos
persistência do estado da política
serving
logs de decisão
monitoramento
drift
documentação
governança
```

Componentes adicionais como RAG, agentes, guardrails, red-team, Prometheus e DVC existem como extensões, mas não são necessários para compreender o fluxo principal do Datathon.

---

## 17. LGPD e governança

A solução segue princípios de minimização e finalidade.

O projeto não utiliza dados reais de clientes da instituição, nem identificadores pessoais reais.

`customer_ref` é um identificador técnico criado para rastreabilidade acadêmica.

Não são necessários atributos como:

```text
renda
patrimônio
gênero
raça
```

A política utiliza atributos operacionais relacionados à campanha.

Algumas ofertas exigem:

```text
requires_human_approval = true
```

mantendo human-in-the-loop para decisões que merecem revisão adicional.

Recomendações e logs devem ter política de retenção definida em uma implantação real.

---

## 18. Limitações

Esta solução é uma demonstração acadêmica.

Principais limitações:

- o Bank Marketing registra conversão factual, mas não múltiplas ofertas concorrentes;
- catálogo de ofertas e reward por braço são experimentais/sintéticos;
- resultados são provenientes de simulação offline;
- não existe teste A/B online real;
- não existe impacto financeiro real comprovado;
- os resultados não devem ser extrapolados diretamente para clientes bancários;
- a política deve passar por validação estatística, jurídica, ética e operacional antes de qualquer produção real.

---

## 19. Como executar localmente — Windows / PowerShell

### Requisitos

```text
Python 3.12+
Git
```

### Criar ambiente

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Instalar

```powershell
python -m pip install -e ".[dev]"
```

Para execução programática do notebook:

```powershell
python -m pip install nbformat nbclient ipykernel
```

### Dataset

Obter no Kaggle e colocar exatamente em:

```text
data\kaggle\bank-additional-full.csv
```

### Processar Kaggle

```powershell
python -m datathon_fase5.data.kaggle_bank_marketing `
  --input .\data\kaggle\bank-additional-full.csv `
  --output .\data\processed\bank_marketing_processed.csv `
  --metadata .\data\processed\bank_marketing_metadata.json `
  --reference-output .\data\processed\bank_marketing_reference.csv `
  --current-output .\data\processed\bank_marketing_current.csv
```

### Gerar camada experimental

```powershell
python -m datathon_fase5.data.enrichment `
  --processed .\data\processed\bank_marketing_processed.csv `
  --output-dir .\data\synthetic_enrichment `
  --reports-dir .\reports `
  --seed 42
```

### Avaliar políticas

```powershell
python -m datathon_fase5.evaluation.offline_policy_eval `
  --processed .\data\processed\bank_marketing_processed.csv `
  --metrics .\artifacts\policy_metrics.json `
  --report .\reports\offline-evaluation.md `
  --golden .\data\golden_set\evaluation_cases.jsonl `
  --seed 42
```

### Testes

Em ambientes Windows nos quais o diretório temporário global do pytest possua restrição de permissão:

```powershell
python -m pytest tests -q --basetemp .\.pytest_tmp
```

Resultado validado na execução final:

```text
38 passed
```

### Demo

```powershell
python .\demo_recommend.py
```

### API

```powershell
uvicorn datathon_fase5.serving.app:create_app --factory
```

### MLflow

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
mlflow ui --backend-store-uri .\mlruns
```

---

## 20. Estrutura principal

```text
artifacts/
configs/
data/
  golden_set/
  kaggle/
  processed/
  synthetic_enrichment/
docs/
mlruns/
monitoring/
notebooks/
  01_eda.ipynb
reports/
src/
  datathon_fase5/
tests/
demo_recommend.py
pyproject.toml
requirements.txt
README.md
```

---

## 21. Testes e qualidade

Suíte automatizada final:

```text
38 passed
```

Comando validado:

```powershell
python -m pytest tests -q --basetemp .\.pytest_tmp
```

Checkers adicionais podem ser executados quando disponíveis:

```powershell
python -m ruff check src tests --no-cache
python -m mypy src --ignore-missing-imports
python -m bandit -r src -c pyproject.toml
```

A prioridade da entrega é:

```text
pytest
pipeline
demo
```

---

## 22. Checklist da rubrica

### Etapa 0 — Organização

- [x] README
- [x] requirements.txt / pyproject.toml
- [x] instruções de execução
- [ ] repositório GitHub público — pendente até publicação final

### Etapa 1 — Kaggle e EDA

- [x] fonte Kaggle documentada
- [x] `bank-additional-full.csv` utilizado
- [x] notebook executado
- [x] EDA
- [x] tratamento do dataset
- [x] `duration` removida por leakage

### Etapa 2 — Preparação

- [x] target `converted`
- [x] features compatíveis com schema real
- [x] nenhuma coluna `balance` artificial

### Etapa 3 — Baseline e adaptativo

- [x] baseline determinístico
- [x] Thompson Sampling
- [x] estado alpha/beta persistido
- [x] Thompson supera baseline oficial

### Etapa 4 — Avaliação

- [x] métricas da política
- [x] Golden Set com exatamente 5 casos
- [x] reason codes
- [x] interpretação das recomendações

### Etapa 5 — Serviço / Demo

- [x] script Python
- [x] FastAPI
- [x] `/health`
- [x] `/decision`
- [x] `/docs`
- [x] política Thompson no serving

### Etapa 6 — Arquitetura em nuvem

- [x] arquitetura AWS documentada
- [x] S3
- [x] SageMaker / processamento
- [x] ECR
- [x] ECS/Fargate
- [x] CloudWatch
- [x] Secrets Manager
- [x] IAM

### Etapa 7 — MLOps

- [x] MLflow
- [x] parâmetros
- [x] métricas
- [x] artefatos
- [x] run da política Thompson

### Etapa 8 — Demo Day

- [x] sistema produz recomendação real
- [ ] vídeo final com no máximo 5 minutos
- [ ] link do vídeo — pendente até gravação

---

## 23. Repositório público

URL final:

```text
PENDENTE — será preenchida após publicação no GitHub.
```

---

## 24. Vídeo

Link do Demo Day:

```text
PENDENTE — será preenchido após gravação e publicação.
```

Duração máxima exigida:

```text
5 minutos
```

---

## 25. Resultado principal

A execução final demonstra:

```text
Kaggle real
      ↓
41.188 registros
      ↓
duration removida
      ↓
baseline oficial = 13,9118%
      ↓
Thompson Sampling = 21,3630%
      ↓
lift relativo = +53,56%
      ↓
estado aprendido persistido
      ↓
MLflow
      ↓
FastAPI / Demo
      ↓
Golden Set com 5 casos
```

O resultado deve ser interpretado como **experimento acadêmico offline de MLOps e experimentação adaptativa**, e não como impacto comercial comprovado.

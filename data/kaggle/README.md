# Kaggle Source

## Dataset escolhido

Base principal recomendada para esta solucao:

- Nome: Bank Marketing
- Kaggle: https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing
- Dominio: campanhas bancarias e propensao de conversao
- Target original: `y` (`yes`/`no`)
- Target processado: `converted` (`1` para `yes`, `0` para `no`)

Bases alternativas aceitas pelo enunciado:

- https://www.kaggle.com/datasets/tunguz/bank-marketing-data-set
- https://www.kaggle.com/datasets/dharmik34/bank-term-deposit-subscription
- https://www.kaggle.com/datasets/aguado/telemarketing-jyb-dataset

## Como baixar

O Kaggle exige autenticacao, entao o download nao e automatizado por padrao.

1. Baixe a base no Kaggle.
2. Extraia o CSV.
3. Coloque um dos arquivos abaixo nesta pasta:
   - `bank-full.csv`
   - `bank.csv`
   - `bank-additional-full.csv`
   - `bank-additional.csv`

Depois rode:

```powershell
python -m datathon_fase5.data.kaggle_bank_marketing `
  --input data/kaggle/bank-full.csv `
  --output data/processed/bank_marketing_processed.csv `
  --metadata data/processed/bank_marketing_metadata.json `
  --reference-output data/processed/bank_marketing_reference.csv `
  --current-output data/processed/bank_marketing_current.csv
```

Sem arquivo local, o pipeline usa uma amostra sintetica compativel com o schema
Bank Marketing apenas para desenvolvimento e CI. A entrega final deve apontar
para a versao Kaggle baixada.

## Decisoes de tratamento

- `duration` e removida por vazamento temporal: ela so e conhecida apos o
  contato e nao deve entrar em uma decisao pre-contato de oferta.
- Identificadores pessoais nao sao usados.
- O projeto nao usa renda, patrimonio, genero, raca ou atributos protegidos.
- Campos de campanha anteriores sao mantidos como contexto operacional, mas
  devem ser reavaliados antes de qualquer uso real regulado.

## Licenca e limitacoes

Preserve a pagina Kaggle original no relatorio final e confira a licenca
vigente no momento do download. Esta solucao e academica e nao declara prontidao
para producao bancaria real.

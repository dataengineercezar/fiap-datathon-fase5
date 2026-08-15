# Model Card

## Modelo

- Nome: bank-marketing-propensity-baseline
- Tipo: classificador tabular de propensao
- Versao: 0.1.0
- Responsavel: grupo-xx
- Status: baseline local para Datathon 7-MLET

## Uso Pretendido

Estimar propensao de conversao (`converted`) a partir da base Kaggle Bank
Marketing processada sem a coluna de vazamento temporal `duration`. O baseline
serve como referencia MLOps e sinal auxiliar para a plataforma de ofertas
financeiras adaptativas; ele nao aprova produtos financeiros sozinho.

## Dados

- Fonte factual: Kaggle Bank Marketing, documentada em `data/kaggle/README.md`.
- Fallback local: amostra sintetica compativel com o schema Bank Marketing.
- Target: `converted`.
- Remocoes criticas: `duration`, por ser informacao pos-contato.
- Enriquecimento: `offer_catalog`, `offer_events` e `delayed_rewards` em
  `data/synthetic_enrichment/`.
- Versionamento: DVC para dados derivados e MLflow para experimentos.

## Metricas Locais

Execucao de 2026-05-26 com fallback compativel Bank Marketing:

| Metrica | Valor |
| --- | ---: |
| accuracy | 0.830 |
| precision | 0.087 |
| recall | 0.085 |
| f1 | 0.086 |
| roc_auc | 0.535 |

As metricas refletem baseline inicial e classe positiva rara. Para a banca, a
evidencia principal e a rastreabilidade do ciclo MLOps e a comparacao de
politicas adaptativas, nao uma promessa de performance produtiva.

## Fairness e Suitability

- Nao usar atributos protegidos, identificadores reais ou renda/patrimonio real.
- Medir distribuicao de exposicao por segmentos sinteticos e canal.
- Ofertas `term_deposit_bonus` e `advisor_callback` exigem revisao humana.
- Qualquer mudanca de catalogo deve passar por approval gate.

## Limitacoes

- A camada de recompensa e sintetica e valida engenharia, nao retorno real.
- A base Kaggle e historica e nao representa clientes reais da instituicao.
- O fallback local existe para reproducibilidade sem credenciais Kaggle.
- Artefatos `joblib` devem ser carregados apenas quando confiaveis.

## Aprovacao

- Owner tecnico: TBD
- Owner de negocio: TBD
- Cadencia de revisao: a cada nova politica ou antes do Demo Day

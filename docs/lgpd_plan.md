# Plano LGPD

## Finalidade

Demonstrar uma plataforma educacional de experimentacao adaptativa em ofertas
financeiras usando base publica Kaggle e enriquecimento sintetico. A solucao nao
usa dados reais de clientes nem executa decisao financeira real.

## Base Legal e Minimizacao

- Base factual publica: Kaggle Bank Marketing, sem identificadores reais no Git.
- Identificador tecnico: `customer_ref`, criado para rastreabilidade local.
- Atributos protegidos, renda real, patrimonio real e documentos pessoais nao
  devem ser usados.
- Logs registram apenas `context_ref`, decisao, reason codes e versao da politica.

## Retencao

- Dados brutos Kaggle: fora do Git, com download documentado.
- Dados processados e sinteticos: versionados para reproducibilidade do datathon.
- Logs de decisao: artefatos locais, renovados por execucao e ignorados no Git.
- Segredos: `.env` local, nunca versionado.

## Direitos e Incidentes

- Qualquer dataset novo deve passar por revisao de fonte, licenca e colunas.
- Vazamento de PII em logs ou prompts bloqueia promocao da politica.
- Incidentes devem ser registrados no System Card e gerar rotacao de segredos se
  houver credenciais envolvidas.

## Checklist

- `duration` removida antes de treino/decisao.
- Sem dados pessoais reais nos exemplos.
- PII mascarada por guardrail.
- Ofertas sensiveis exigem humano no loop.
- Fairness de exposicao monitorado por segmento sintetico.

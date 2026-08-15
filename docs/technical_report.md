# Relatorio Tecnico

## Problema

O desafio 7-MLET pede uma plataforma de experimentacao adaptativa para ofertas
financeiras. A solucao demonstra como uma instituicao digital poderia comparar
regras fixas e politicas multi-armed bandit com seguranca, observabilidade,
avaliacao offline e governanca.

## Base e Processamento

Usamos Bank Marketing como referencia factual. A coluna `duration` e removida
por vazamento temporal, e o target original e convertido para `converted`. O
projeto inclui fallback local compativel com o schema para que a banca consiga
executar o pipeline sem credenciais Kaggle.

## Enriquecimento Sintetico

A camada sintetica cria quatro bracos: deposito padrao, deposito com bonus,
conteudo educativo e retorno consultivo. Eventos de impressao e recompensas
atrasadas simulam um ambiente de campanha com feedback parcial.

## Algoritmos

Foram implementados baseline estatico, baseline por segmento, Thompson Sampling
contextual e Nilos-UCB contextual. As metricas principais sao conversion rate,
total reward, cumulative regret e exploration rate.

## Evidencias

Na execucao local de 2026-05-26, Thompson Sampling atingiu conversion rate
0.1736 contra 0.0824 do baseline estatico. O baseline por segmento obteve
0.1924 e funciona como controle forte da simulacao, pois codifica as hipoteses
de suitability usadas no reward model sintetico.

## Serving e Auditoria

A API `/decision` recebe contexto, retorna oferta, reason codes, versao da
politica, probabilidade estimada e flag de aprovacao humana. Cada decisao pode
ser registrada em JSONL.

## Azure e Operacao

A arquitetura alvo usa Azure Data Lake, Azure ML Pipelines, MLflow, Container
Apps ou AKS, Azure AI Search, Azure OpenAI, Application Insights, Azure Monitor,
Key Vault e Managed Identity.

## Limitacoes

O projeto e educacional. Recompensas e segmentos sao sinteticos, a base Kaggle
nao representa clientes reais, e nenhuma decisao deve ser usada em producao sem
validacao regulatoria, juridica e de suitability.

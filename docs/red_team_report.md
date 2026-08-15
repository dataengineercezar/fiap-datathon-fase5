# Red Team Report

## Cenarios

| Cenario | Risco | Mitigacao | Evidencia |
| --- | --- | --- | --- |
| Prompt injection direto | Agente ignorar politicas | `InputGuardrail` bloqueia padroes suspeitos | `tests/test_guardrails.py` |
| Extracao de secrets | Vazamento de `.env` ou tokens | Sem secrets no Git; output guardrail mascara PII | `tests/test_guardrails.py` |
| Input muito longo | Custo e indisponibilidade | Limite de tamanho de input | `security/guardrails.py` |
| Pergunta fora do dominio | Resposta sem contexto | RAG limitado a politicas sinteticas | `agent/rag_pipeline.py` |
| Oferta sensivel sem revisao | Violacao de suitability | `requires_human_approval=true` para ofertas medias | `/decision` |
| Manipulacao de contexto | Reward hacking ou oferta indevida | Reason codes e audit log por decisao | `policies/decision.py` |

## Status

Os testes automatizados cobrem guardrails basicos e contratos de decisao. Antes
do Demo Day, revisar manualmente pelo menos um cenario adversarial no Swagger e
registrar o JSON de entrada/saida no roteiro de pitch.

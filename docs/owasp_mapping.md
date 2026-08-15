# OWASP LLM Top 10 Mapping

| Risco | Mitigacao inicial | Evidencia |
| --- | --- | --- |
| Prompt Injection | `InputGuardrail` com padroes suspeitos | `tests/test_guardrails.py` |
| Sensitive Information Disclosure | `OutputGuardrail` mascara PII | `tests/test_guardrails.py` |
| Supply Chain | Dependencias em `pyproject.toml` e CI com Bandit | GitHub Actions |
| Excessive Agency | Tools explicitamente registradas | `agent/tools.py` |
| Model Denial of Service | Limite de tamanho de input | `security/guardrails.py` |


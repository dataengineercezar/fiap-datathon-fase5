# Arquitetura-Alvo Azure

```mermaid
flowchart LR
    A[Kaggle Dataset] --> B[Azure Data Lake Storage Gen2]
    B --> C[Azure ML Pipeline: Ingestao + Processamento]
    C --> D[Feature/Decision Dataset]
    D --> E[Azure ML Experiments + MLflow]
    E --> F[Policy Registry]
    F --> G[Azure Container Apps / AKS FastAPI]
    G --> H[Decision Log: Azure Monitor + Log Analytics]
    G --> I[Azure AI Search: Politicas RAG]
    I --> J[Azure OpenAI / Assistente]
    G --> K[Application Insights]
    K --> L[Dashboards + Alertas]
    M[Key Vault + Managed Identity] --> C
    M --> G
    N[Human Approval Gate] --> F
```

## Mapeamento de servicos

| Camada | Servico Azure | Papel |
| --- | --- | --- |
| Dados | Azure Data Lake Storage Gen2 | Armazenar Kaggle, processado e enriquecimento sintetico |
| Orquestracao | Azure ML Pipelines | Executar ingestao, enriquecimento, treino e avaliacao |
| Experimentos | Azure ML + MLflow | Rastrear metricas, parametros e artefatos |
| API | Azure Container Apps ou AKS | Servir decisao auditavel e endpoints de saude |
| RAG | Azure AI Search + Azure OpenAI | Recuperar politicas internas sinteticas e explicar decisoes |
| Observabilidade | Application Insights + Azure Monitor | Latencia, erros, decisoes, drift e recompensa |
| Segredos | Azure Key Vault + Managed Identity | Credenciais sem secrets no codigo |
| Governanca | Azure ML Registry + approval gate | Versionar politica, aprovar promocao e rollback |

## FinOps qualitativo

- Desenvolvimento: Container Apps com escala minima zero, storage barato e runs sob demanda.
- Demo: uma replica pequena da API e execucao batch de avaliacao offline.
- Escala: aumentar replicas da API, separar fila de decisao e usar AKS apenas se houver necessidade de controle fino.
- Reducao: desligar compute de treino e manter apenas storage, registry e logs essenciais.

## Trade-offs

- Container Apps reduz complexidade operacional para demo; AKS oferece mais controle para alto volume.
- Azure AI Search e Azure OpenAI entram apenas para o assistente/RAG, nao para a decisao deterministica.
- A promocao de politica deve exigir aprovacao humana antes de qualquer rollout controlado.


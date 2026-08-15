"""FastAPI application factory for model and agent serving."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from datathon_fase5.agent.rag_pipeline import build_rag_from_directory
from datathon_fase5.agent.react_agent import create_datathon_agent
from datathon_fase5.agent.tools import build_default_tools
from datathon_fase5.models.inference import load_model, predict_records
from datathon_fase5.monitoring.metrics import REQUEST_COUNT, REQUEST_LATENCY
from datathon_fase5.policies.decision import append_decision_log, decide_offer
from datathon_fase5.security.guardrails import InputGuardrail


def create_app() -> Any:
    try:
        from fastapi import FastAPI, HTTPException
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
        from starlette.responses import Response
    except ImportError as exc:
        raise RuntimeError("FastAPI serving dependencies are not installed.") from exc

    app = FastAPI(title="Datathon 7-MLET API", version="0.1.0")
    input_guardrail = InputGuardrail()
    model_path = Path(os.getenv("MODEL_ARTIFACT_PATH", "artifacts/model.joblib"))
    knowledge_dir = Path(os.getenv("KNOWLEDGE_BASE_PATH", "data/knowledge_base"))
    model = load_model(model_path)
    rag = build_rag_from_directory(knowledge_dir) if knowledge_dir.exists() else None
    agent = create_datathon_agent(build_default_tools(rag))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict")
    def predict(payload: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            features = payload.get("features", [])
            if not isinstance(features, list):
                raise HTTPException(status_code=422, detail="features must be a list")
            predictions = predict_records(model, features)
            REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()
            return {
                "predictions": predictions,
                "model": "bank-marketing-propensity-baseline",
                "model_loaded": model is not None,
            }
        finally:
            REQUEST_LATENCY.labels(endpoint="/predict").observe(time.perf_counter() - start)

    @app.post("/agent")
    def agent_answer(payload: dict[str, Any]) -> dict[str, str]:
        question = str(payload.get("question", ""))
        validation = input_guardrail.validate(question)
        if not validation.is_valid:
            REQUEST_COUNT.labels(endpoint="/agent", status="blocked").inc()
            raise HTTPException(status_code=400, detail=validation.reason)
        answer = agent.run(question)
        REQUEST_COUNT.labels(endpoint="/agent", status="success").inc()
        return {"answer": answer}

    @app.post("/decision")
    def decision(payload: dict[str, Any]) -> dict[str, Any]:
        context = payload.get("context", {})
        if not isinstance(context, dict) or not context:
            REQUEST_COUNT.labels(endpoint="/decision", status="invalid").inc()
            raise HTTPException(status_code=422, detail="context must be a non-empty object")
        decision_result = decide_offer(context)
        log_path = append_decision_log(decision_result, context)
        REQUEST_COUNT.labels(endpoint="/decision", status="success").inc()
        return {**decision_result, "audit_log": str(log_path)}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app

.PHONY: install kaggle enrichment knowledge eda evaluate policy-eval test lint typecheck security ci serve train drift

install:
	python -m pip install -e ".[dev,llm]"

kaggle:
	python -m datathon_fase5.data.kaggle_bank_marketing --output data/processed/bank_marketing_processed.csv --metadata data/processed/bank_marketing_metadata.json --reference-output data/processed/bank_marketing_reference.csv --current-output data/processed/bank_marketing_current.csv

enrichment:
	python -m datathon_fase5.data.enrichment --processed data/processed/bank_marketing_processed.csv --output-dir data/synthetic_enrichment --reports-dir reports

knowledge:
	python -m datathon_fase5.data.knowledge --knowledge-dir data/knowledge_base --golden-set data/golden_set/golden_set.json

eda:
	python -m datathon_fase5.data.eda --data data/processed/bank_marketing_processed.csv --target converted --output docs/eda_report.md

evaluate:
	python -m datathon_fase5.evaluation.run_rag_eval --knowledge-dir data/knowledge_base --golden-set data/golden_set/golden_set.json --output artifacts/rag_metrics.json

policy-eval:
	python -m datathon_fase5.evaluation.offline_policy_eval --processed data/processed/bank_marketing_processed.csv --metrics artifacts/policy_metrics.json --report reports/offline-evaluation.md --golden data/golden_set/evaluation_cases.jsonl

test:
	pytest tests --cov=src --cov-report=term-missing --cov-fail-under=60

lint:
	ruff check src tests

typecheck:
	mypy src --ignore-missing-imports

security:
	bandit -r src -c pyproject.toml

ci: lint typecheck security test

serve:
	uvicorn datathon_fase5.serving.app:create_app --factory --reload

train:
	python -m datathon_fase5.models.train --data data/processed/bank_marketing_processed.csv --target converted

drift:
	python -m datathon_fase5.monitoring.drift --reference data/processed/bank_marketing_reference.csv --current data/processed/bank_marketing_current.csv --output artifacts/drift_report.json

# CiteSure developer commands. Run `make help` for the list.
PY ?= python3.11
VENV := .venv
BIN := $(VENV)/bin
PYTHON := $(BIN)/python

.PHONY: help setup lock run test lint eval eval-full gate compare validate calibrate build-golden promote promote-drafts upload-golden export-failures simulate ingest clean

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup:  ## create .venv, install everything, copy .env.example to .env
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt
	@test -f .env || cp .env.example .env
	@echo "Done. Activate with: source $(VENV)/bin/activate"

lock:  ## freeze the exact tested versions to requirements.lock.txt
	$(BIN)/pip freeze --exclude-editable > requirements.lock.txt

run:  ## start the Streamlit app on http://localhost:8501
	$(BIN)/streamlit run streamlit_app.py

test:  ## unit tests + golden validation + the eval gate (smoke split)
	$(PYTHON) -m pytest

lint:  ## ruff
	$(BIN)/ruff check .

eval:  ## run the smoke split for v2 and v1 and print scorecards
	$(PYTHON) -m evals.runner --split smoke --version v2 --compare v1

eval-full:  ## run every split for v2
	$(PYTHON) -m evals.runner --split all --version v2

gate:  ## the CI gate exactly as CI runs it (exit 1 on failure)
	$(PYTHON) -m pytest tests/evals

compare:  ## v1 vs v2 experiment (Langfuse if keys are set, else local table)
	$(PYTHON) -m evals.run_experiment --versions v1 v2 --split dev

validate:  ## quality checks on data/golden.jsonl
	$(PYTHON) -m scripts.validate_golden

calibrate:  ## judge TPR / TNR against human labels
	$(PYTHON) -m evals.calibrate_judge

build-golden:  ## generate 40 synthetic drafts from dimension tuples
	$(PYTHON) -m scripts.build_golden --n 40

promote:  ## add reviewed production candidates to the golden set
	$(PYTHON) -m scripts.promote_candidates

promote-drafts:  ## add reviewed synthetic drafts to the golden set
	$(PYTHON) -m scripts.promote_candidates --drafts

upload-golden:  ## push the golden set to the Langfuse dataset citesure-golden
	$(PYTHON) -m scripts.upload_golden

export-failures:  ## flagged runs -> data/candidates.jsonl
	$(PYTHON) -m scripts.export_failures

simulate:  ## send ~100 simulated questions (fills the dashboard)
	$(PYTHON) -m scripts.simulate_traffic --n 100

ingest:  ## real PDFs in data/papers/ -> chunks (+ Qdrant in live mode)
	$(PYTHON) -m app.ingest --strategy v2

clean:  ## remove local runs and caches (keeps .venv)
	rm -rf runs .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

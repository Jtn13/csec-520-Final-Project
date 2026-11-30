# Phishing-email project (Project 3). `make help` lists targets. `make reproduce` runs the whole pipeline in order.
# Frozen-evaluation safety: once results/freeze_manifest.json exists, every target that could change a frozen file
# (data, splits, training, scores, calibration) refuses to run unless you pass FORCE=1. The test split is scored once
# (results/TEST_EVALUATED.lock). Raw data is NOT in Git: copy it into data/raw/ first, then `make check-raw`.

SHELL := /bin/bash
export PYTHONPATH := .
VENV := .venv
PY := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
TAG ?= cnn

.PHONY: help setup dirs check-raw test lint guard-unfrozen \
	build-clean audit-sample audit-score splits stress-data data probe \
	baselines smoke train leakage scores robustness e1 calibrate freeze final-test stress-eval figures bundle \
	pre-freeze post-freeze reproduce clean clean-results

help:
	@echo "SETUP"
	@echo "  make setup          create .venv and install requirements"
	@echo "  make test | lint    unit tests | byte-compile check"
	@echo "PART 1 - data (writes data/clean.parquet, splits.csv, stress_*)"
	@echo "  make data           = build-clean + audit-sample + audit-score + splits + stress-data"
	@echo "  make probe          overlap of the 4 candidate stress corpora with D1 (needs all 4 stress CSVs)"
	@echo "PART 3/4 - models and evaluation (validation only until freeze)"
	@echo "  make baselines      B0/B1 on validation          make train     full CNN (B2) -> artifacts/cnn.pt"
	@echo "  make smoke          2-epoch CNN smoke test       make leakage   split/vocab/stress leakage check"
	@echo "  make scores | robustness | e1 | calibrate | freeze"
	@echo "AFTER THE FREEZE"
	@echo "  make final-test     score TEST once (refuses if results/TEST_EVALUATED.lock exists)"
	@echo "  make stress-eval | figures | bundle   (bundle -> results_bundle.zip for the report)"
	@echo "AGGREGATES"
	@echo "  make pre-freeze | post-freeze | reproduce"
	@echo "  make clean          remove caches only;  make clean-results  (blocked after the freeze)"

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip
	$(VENV)/bin/python -m pip install -r requirements.txt

dirs:
	mkdir -p artifacts results/figures audit data/raw/d1 data/raw/stress docs

test:
	$(PY) -m pytest -q tests

lint:
	$(PY) -m py_compile src/*.py tests/*.py

guard-unfrozen:
	@if [ -f results/freeze_manifest.json ] && [ "$(FORCE)" != "1" ]; then \
		echo "REFUSING: results/freeze_manifest.json exists, so data/models are frozen. Use FORCE=1 only if you will document why."; exit 1; fi

# ---------------- PART 1: data ----------------
build-clean: dirs guard-unfrozen
	$(PY) -m src.build_clean

audit-sample: dirs
	$(PY) src/audit_sample.py

audit-score:
	$(PY) src/audit_score.py

splits: guard-unfrozen
	$(PY) src/make_splits.py

stress-data: guard-unfrozen
	$(PY) -m src.build_stress

data: build-clean audit-sample audit-score splits stress-data

probe: dirs
	$(PY) -m src.overlap_probe

# ---------------- PART 3: models (validation only) ----------------
baselines: dirs guard-unfrozen
	$(PY) -m src.run_baselines

smoke: dirs
	$(PY) -m src.cnn_train --smoke

train: dirs guard-unfrozen
	$(PY) -m src.cnn_train

leakage:
	$(PY) -m src.leakage_check

# ---------------- PART 4: scoring (validation only until freeze) ----------------
scores: dirs guard-unfrozen
	$(PY) -m src.export_scores --tag $(TAG)

robustness:
	$(PY) -m src.bootstrap_ci

e1:
	$(PY) -m src.e1_features

calibrate: guard-unfrozen
	$(PY) -m src.calibrate

freeze:
	$(PY) -m src.freeze --tag $(TAG)

# ---------------- AFTER THE FREEZE ----------------
final-test:
	@if [ -f results/TEST_EVALUATED.lock ]; then \
		echo "SKIPPING: test already scored ($$(cat results/TEST_EVALUATED.lock)). Report results/final_test.json. For a fresh reproduction in a NEW clone, there is no lock."; \
	else $(PY) -m src.final_eval --tag $(TAG); fi

stress-eval:
	$(PY) -m src.stress_eval --tag $(TAG)

figures:
	$(PY) -m src.make_figures

metrics:
	$(PY) -m src.make_metrics

# ---------------- AGGREGATES ----------------
pre-freeze: baselines train leakage scores robustness e1 calibrate
post-freeze: freeze final-test stress-eval leakage figures metrics

# Full pipeline in the order used by the team. Raw data must already be in data/raw/.
reproduce: check-raw test data pre-freeze post-freeze

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf .pytest_cache

clean-results: guard-unfrozen
	rm -f results/*.png results/*.json results/*.csv && rm -rf results/figures

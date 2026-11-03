.PHONY: setup test lint typecheck check manifest extract clean help

PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

# Corpus location. Overridable so the pipeline can run against a corpus that
# lives outside the repository entirely (the safest configuration).
DATA_DIR ?= data
MANIFEST ?= $(DATA_DIR)/MANIFEST.md

help:
	@echo "setup     create $(VENV) and install the package with dev extras"
	@echo "test      run the test suite (synthetic fixtures only)"
	@echo "lint      ruff check + format check"
	@echo "typecheck mypy over src/"
	@echo "check     lint + typecheck + test"
	@echo "manifest  verify local corpus files against $(MANIFEST)"
	@echo "extract   source -> ExtractedUnit stream, with a fidelity report"

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e ".[dev,symbolic]"
	@echo "Embeddings and the index need the 'retrieval' extra (it pulls torch):"
	@echo "  $(BIN)/python -m pip install -e '.[retrieval]'"

test:
	$(BIN)/python -m pytest

check: lint typecheck test

lint:
	$(BIN)/python -m ruff check src tests scripts
	$(BIN)/python -m ruff format --check src tests scripts

typecheck:
	$(BIN)/python -m mypy src

manifest:
	$(BIN)/python scripts/verify_manifest.py --manifest $(MANIFEST) --data-dir $(DATA_DIR)

extract:
	$(BIN)/python scripts/extract_corpus.py --data-dir $(DATA_DIR) --extractor latex --encoding latin-1

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache

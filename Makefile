# Common tasks. Everything runs through `uv run`, so no virtualenv activation is needed.
# Pass manifest ids or options with ARGS, e.g. `make fetch ARGS="coconut --force"`.

.DEFAULT_GOAL := help
KIT := uv run research-etl-kit
ONTO := uv run ontokit
# A second, torch-free environment used only by `make test-core`.
CORE_ENV := .venv-core
ARGS ?=

.PHONY: help setup doctor fetch extract index search all resolve status test clean-data \
	onto-setup onto-doctor wordnet onto-import concepts bench bench-run test-core \
	sql-snapshot sql-import

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-11s %s\n", $$1, $$2}'

setup: ## Check prerequisites and install the Python environment
	@command -v uv >/dev/null || { echo "uv is not installed. Install it: brew install uv"; exit 1; }
	uv sync
	@$(KIT) doctor

doctor: ## Check pandoc, optional extractors and network access
	@$(KIT) doctor

fetch: ## Download raw sources into data/raw/
	$(KIT) fetch $(ARGS)

extract: ## Extract text into data/processed/ (also rebuilds the search index)
	$(KIT) extract $(ARGS)

index: ## Rebuild the search index and data/processed/INDEX.md
	$(KIT) index

search: export Q := $(Q)
search: ## Search the corpus, e.g. make search Q="causal inner product"
	@test -n "$$Q" || { echo 'Usage: make search Q="your query"'; exit 1; }
	@$(KIT) search "$$Q" $(ARGS)

all: fetch extract ## Fetch, then extract

resolve: ## Suggest arXiv versions of non-arXiv resources
	$(KIT) resolve $(ARGS)

status: ## Show per-resource progress
	@$(KIT) status

test: ## Run all tests for both packages (installs the [models] and [postgres] extras)
	uv sync --extra models --extra postgres
	ONTOKIT_REQUIRE_MODELS=1 uv run pytest $(ARGS)

test-core: ## Run the ontokit tests in a separate environment without torch
	UV_PROJECT_ENVIRONMENT=$(CORE_ENV) uv sync
	@UV_PROJECT_ENVIRONMENT=$(CORE_ENV) uv run --no-sync python -c "import importlib.util as u, sys; sys.exit('torch is installed in $(CORE_ENV)' if u.find_spec('torch') else 0)"
	UV_PROJECT_ENVIRONMENT=$(CORE_ENV) uv run --no-sync pytest tests/ontokit $(ARGS)

onto-setup: ## Install ontokit with the [models] extra, then `ontokit doctor`
	uv sync --extra models
	@$(ONTO) doctor

onto-doctor: ## Check ontokit's extras, devices, data directory and WordNet
	@$(ONTO) doctor

wordnet: ## Download the pinned WordNet 3.0 into data/ontokit/wordnet/ (10 MB)
	$(ONTO) wordnet download

onto-import: ## Import a WordNet subtree, e.g. make onto-import ARGS="animal.n.01 --max-depth 3"
	$(ONTO) wordnet import $(ARGS)

sql-snapshot: ## Read a database catalog, e.g. make sql-snapshot ARGS="--engine postgres -o data/ontokit/snapshots/shop.json"
	$(ONTO) sql snapshot $(ARGS)

sql-import: ## Build a graph from a catalog snapshot, e.g. make sql-import ARGS="data/ontokit/snapshots/shop.json"
	$(ONTO) sql import $(ARGS)

concepts: ## List concepts, e.g. make concepts ARGS="-g wn-animal-n-01 -q dog"
	@$(ONTO) concepts list $(ARGS)

bench: ## List the reproduction targets (expected values, tolerances, corpus refs)
	@$(ONTO) bench list $(ARGS)

bench-run: ## Run the reproduction targets (P0: each reports "not implemented")
	@$(ONTO) bench run $(ARGS)

clean-data: ## Delete data/ (all downloads and outputs)
	rm -rf data

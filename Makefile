# Common tasks. Everything runs through `uv run`, so no virtualenv activation is needed.
# Pass manifest ids or options with ARGS, e.g. `make fetch ARGS="coconut --force"`.

.DEFAULT_GOAL := help
KIT := uv run research-etl-kit
ARGS ?=

.PHONY: help setup doctor fetch extract index search all resolve status test clean-data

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

test: ## Run the test suite
	uv run pytest $(ARGS)

clean-data: ## Delete data/ (all downloads and outputs)
	rm -rf data

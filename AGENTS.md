# AGENTS.md

## Purpose

This repo is for surveying the state of the art in NLP as of late 2026 and planning research projects for 2027. The focus is on how ideas, intent and reasoning can be represented and quantified: the geometry of concepts in language models, interpretability of reasoning, formal and probabilistic "languages of thought", and compositional mathematical models of meaning.

Language is not assumed to be the medium of reasoning. It is one interface to it, so non-linguistic and latent representations are in scope.

## Layout

- `README.md` — the curated reading list, grouped by research thread. Keep it the single source of truth for resources.
- `resources/manifest.csv` — machine-readable list of every resource (one row per URL), the input to the toolkit.
- `src/research_etl_kit/`, `tests/`, `TOOLKIT.md` — the Python ingestion toolkit (fetch → extract → normalize). Run with `make …` (see `make help`) or `uv run research-etl-kit …`.
- `src/ontokit/`, `tests/ontokit/`, `ONTOKIT.md` — the ontology toolkit (plan: `notes/ontology-toolkit-plan.md`). Run with `make …` or `uv run ontokit …`. Its core must not import torch; model code lives in `ontokit.models` behind the `[models]` extra.
- `SNOWFLAKE-SNAPSHOT.md` — a standalone guide for someone outside the project who is asked to take a Snowflake catalog snapshot. A test keeps its statement list in step with the code. The reader it uses, `src/ontokit/ir/io/sql/catalog_reader.py`, must stay a single file that imports only the standard library, because people run it without this project.
- `data/` — git-ignored output of both toolkits (raw downloads, extracted text, reports, search index; `data/ontokit/` holds concept graphs, activation caches and WordNet).
- `pocs/` (when added) — proofs of concept. One subfolder per POC, each with its own README stating the question, method, how to run it, and results.
- `notes/` — paper notes and 2027 project plans.

## Conventions for agents

- When adding a resource to `README.md`, put it under the right thread with title, authors, venue/year, a one-line summary, and a link. Prefer arXiv abstract pages or official proceedings links. Verify that links resolve and do not invent citations. Add a matching row to `resources/manifest.csv`.
- Keep POCs small and reproducible: pin dependencies, use a fixed random seed, and document hardware needs (for example, which open-weight model and how much GPU memory).
- Don't commit model weights, large datasets or secrets. Use `.gitignore` and download scripts.
- Mark claims in notes as either established (cited) or speculative.
- To browse concept graphs and reproduction targets, use the `ontokit` MCP server or `uv run ontokit …`. Run `make test` (both packages) and `make test-core` (ontokit without torch) before committing ontokit changes.
- To find what the corpus says, use the `research` MCP server (`search`, then `get_section`) or `uv run research-etl-kit search "…"`; `data/processed/INDEX.md` maps every document's sections. Cite corpus passages by their `<doc id>#<section>` ref plus the paper's link. If `data/` is missing, run `make all` first.

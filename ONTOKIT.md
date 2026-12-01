# ontokit — ontology toolkit grounded in model internals

A concept graph whose nodes are tied to specific places in specific language models, and
whose every claim carries tested, controlled evidence. The design and its sources are in
[`notes/ontology-toolkit-plan.md`](notes/ontology-toolkit-plan.md). This is **phase P0
(foundations)**: the data model, storage, model access and one end-to-end measurement.
The analysis modules (geometry, steering, alignment, …) come in P1 and later.

## Setup

```bash
make onto-setup     # uv sync --extra models (torch, transformers), then `ontokit doctor`
make wordnet        # pinned WordNet 3.0 into data/ontokit/wordnet/ (10 MB, sha256-checked)
make test           # both packages, all tests
make test-core      # ontokit tests in a separate environment without torch
```

The core (IR, store, WordNet import, bench registry, CLI, MCP server) needs no torch;
`uv sync` without extras is enough for it. Every new dependency is pinned exactly in
`pyproject.toml`. Nothing downloads model weights unless you run `ontokit cache` on a hub
model; the two default models (`gemma-2-2b`, `llama-3.1-8b`) are gated on Hugging Face and
pinned by commit in `src/ontokit/models/registry.yaml`.

## Usage

```bash
uv run ontokit wordnet import animal.n.01 --max-depth 3    # -> graph wn-animal-n-01
uv run ontokit graphs
uv run ontokit concepts list -g wn-animal-n-01 -q dog
uv run ontokit concepts show wn30:dog.n.01 -g wn-animal-n-01    # neighbours, groundings, evidence
uv run ontokit export jsonld -g wn-animal-n-01 -o animals.jsonld
uv run ontokit cache --model tiny:llama --prompts-file prompts.txt --locus resid_post:0-2 --locus attn_z:1:3
uv run ontokit bench list --phase P1      # published numbers to reproduce
uv run ontokit bench run                  # P0: every target reports "not implemented"
```

`tiny:llama` and `tiny:gemma2` build a small random model locally, to exercise the
pipeline without a download; their activations mean nothing. A locus is
`site[:layer[:head]][@position]`, with `lo-hi` layer ranges.

**For agents (MCP).** `.mcp.json` registers an `ontokit` server (`uv run ontokit mcp`) with
`list_graphs`, `list_concepts`, `show_concept`, `import_wordnet_subtree` and
`list_bench_targets`. Activation caching is not a tool: it is a long model job, so use the
CLI or Python.

## Data model (`ontokit.ir`)

| Record | What it is |
|---|---|
| `Concept` | An opaque id (`c_…`), a typed geometry (direction, polytope, hierarchy node, half-space attribute, manifold with a metric, agent state), labels, and external aliases such as `wn30:dog.n.01`. Names are annotations, not identity. |
| `Grounding` | One concept at one **locus** (model revision, layer, head, site, token position, basis). Holds a measurement vector and an intervention vector separately. A top-level record, so a sweep of hundreds is queryable. |
| `Relation` | `is_a`, `part_of`, lattice meet/join, linear map, attribution edge, co-activation, causal edge; optionally realized by groundings. |
| `Evidence` | A test result about records: metric, value, n, confidence interval, null/ceiling baselines (points or sampled distributions), intervention spec, seed, dataset, scope and corpus refs. |
| `Dataset` | Name, content hash, source, licence, and whether it is synthetic or LLM-generated. |
| `TransferMap`, `Assertion` | *Provisional*: cross-model maps and bitemporal, agent-indexed beliefs. Nothing produces or consumes them yet, so expect changes. |

**Evidence is assessed, not declared.** A record stores results; whether it supports its
claim is computed by a versioned rule (`ontokit.ir.evidence`, rule `p0.1`): the value must
beat every null baseline's tail quantile (not its mean), and its confidence interval must
clear it too, or the result is `inconclusive`. The record's validators only check that it
has what its level needs (L1+: a null, seed, dataset and scope; L3+: an intervention spec;
L3/L4/L6: named baselines).

**Levels are a profile, not a ladder.** Each subject gets a status per rung: L0 proposed,
L1 decodable, L2 structured, L3 causal (suppression), L4 causal (targeting), L5 robust,
L6 transferable. Each is `supported`, `refuted`, `inconclusive`, `mixed` or `untested`. A
concept can be decodable and not causal, which the corpus reports repeatedly
(hierarchical-concepts#21), so a single "highest level" would mislead.

## Storage and caching

- **Graphs** live in `data/ontokit/graphs/<name>/`: one Parquet file per record table
  (typed columns plus the full record as JSON, written through DuckDB),
  `vectors.safetensors`, and `manifest.json` with a sha256 per file and a content hash of
  the whole graph. `store.load` verifies all of them. `store.connect(name)` gives SQL over
  the typed columns.
- **Activations** live in `data/ontokit/cache/activations/`. A run's key is the sha256 of
  (model id, revision, prompts, loci, dtype, device kind, seed); a repeated run is a hit
  and runs no forward pass. Tensors are stored per prompt, so new prompts or loci only
  compute what is missing. Each run records one digest of its activations for comparison
  across machines.
- **Hook points** (`ontokit.models.hooks`) read *and* write at `resid_pre`, `resid_mid`,
  `resid_post`, `attn_z` (one head, before the output projection), `attn_out`, `mlp_out`,
  `embed` and `logits`, for Llama-style and Gemma-2 decoders. Gemma-2 normalizes sublayer
  outputs before adding them, so its `attn_out` and `mlp_out` are not the residual updates;
  see the module docstring.

## What P0 measures

One slice runs the whole path: `ontokit.models.ground.ground_contrast` takes two WordNet
subtrees, caches activations for their lemmas, fits a difference-of-means probe, compares
its held-out balanced accuracy with 200 label shuffles, and writes a dataset, a grounding
and an L1 evidence record. It exists to test the data model against a real measurement.
It is not a finding: P0 has only run it on random tiny models and on synthetic data.

## Conventions

- `data/` is git-ignored: graphs, caches and WordNet are re-creatable. The only WordNet
  data in git is a 60-synset test extract (`tests/ontokit/fixtures/`, with its licence).
- Seeds are explicit arguments everywhere; ids derive from content, so a re-run gives the
  same records and the same graph hash.
- Docstrings cite the corpus as `<doc id>#<section>` where a choice comes from a paper,
  and say so where a choice is ours.
- Add a reproduction target in `src/ontokit/bench/targets.yaml`; implement one by
  registering a function with `ontokit.bench.runner.implements`.

## Known limits

- Prompts run one at a time without padding (exact token positions, but slow); batching
  is P1 work.
- Hook points cover `llama` and `gemma2` model types only, and the model's own basis (no
  SAE or transcoder dictionaries yet).
- No real model runs on the development laptop. Model runs are planned for rented GPU pods, with
  analysis done locally on cached activations (plan §5.1; the workflow is P1.0, plan §8.1).
- The default models have not been loaded by this code: tests never download weights.
  The first real run should check the hook identities in `tests/ontokit/test_hooks.py`
  on Gemma-2-2B.
- MPS and CUDA are selected and keyed correctly, and the cache test passes on MPS; no
  CUDA machine has run it.
- Recomputing a run gives identical bytes on CPU with one prompt at a time, which is all P0
  tests. On a GPU, and once batching exists, expect agreement within a tolerance instead; the
  digest still identifies the stored bytes exactly (plan §8.1).
- There is no schema migration: a stored graph with another `schema_version` is refused.
- Tolerances, phases and hardware tiers in `targets.yaml` are our estimates.

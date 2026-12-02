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

The core (IR, store, WordNet import, database import, bench registry, CLI, MCP server)
needs no torch; `uv sync` without extras is enough for it. Reading a live Postgres or
Snowflake catalog needs that engine's driver: `uv sync --extra postgres` or
`uv sync --extra snowflake`. Every new dependency is pinned exactly in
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
uv run ontokit sql snapshot --engine postgres -o data/ontokit/snapshots/shop.json   # catalog only; see below
uv run ontokit sql import data/ontokit/snapshots/shop.json      # -> graph sql-postgres-<database>
uv run ontokit sql import pg.json dw.json --strip-prefix RO_    # one graph from two catalogs of the same data
uv run ontokit context pack -g sql-postgres-snowflake-shop      # a data map for an LLM session; see below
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
| `Concept` | An opaque id (`c_…`), a typed geometry (direction, polytope, hierarchy node, half-space attribute, manifold with a metric, agent state, or `untyped` when the source suggests none), labels, and external aliases such as `wn30:dog.n.01`. Names are annotations, not identity. |
| `Grounding` | One concept at one **locus** (model revision, layer, head, site, token position, basis). Holds a measurement vector and an intervention vector separately. A top-level record, so a sweep of hundreds is queryable. |
| `Relation` | `is_a`, `part_of`, `has_attribute`, `references` (a named association with a cardinality), lattice meet/join, linear map, attribution edge, co-activation, causal edge; optionally realized by groundings. A `references` relation records how to join it in each database catalog (`joins`), and a `has_attribute` relation where the attribute is stored and its data type (`columns`). |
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

## Seeding a graph from a database (`ontokit.ir.io.sql`)

This reads what a database **declares** about its own structure and turns it into a
concept graph. It is the first slice of a planned pipeline (plan §12); it reads the
catalog only and never a table's rows.

```bash
# Postgres: libpq's own settings (PGHOST, PGDATABASE, PGSERVICE, ~/.pgpass), or a variable
uv run ontokit sql snapshot --engine postgres --dsn-env SHOP_DSN --schema public -o data/ontokit/snapshots/shop.json
# Snowflake: a named connection from the connector's own connections.toml
uv run ontokit sql snapshot --engine snowflake --connection analytics --database ANALYTICS --schema PUBLIC -o data/ontokit/snapshots/dw.json
uv run ontokit sql import data/ontokit/snapshots/shop.json
uv run ontokit concepts show postgres:shop.public.orders -g sql-postgres-shop
```

Two steps, on purpose. `snapshot` writes the catalog to a JSON file; `import` reads only
that file. So credentials never reach ontokit's arguments or files, the snapshot can be
reviewed before anything is built from it, and a graph can be rebuilt without database
access. The snapshot is hashed and recorded as a `Dataset`. Its format is
`ontokit.ir.io.sql.snapshot`; `tests/ontokit/fixtures/sql_snapshot_shop.json` is an
example, and one can be written by hand for an engine with no extractor.

A snapshot names your tables and columns and carries their comments, so keep it under
`data/` (git-ignored), as above, and not in the repository. On a large Snowflake
database pass `--schema` (exact case, repeatable): Snowflake refuses `INFORMATION_SCHEMA`
queries that are not selective enough, and long `SHOW` output may be cut short.
`--dry-run` prints every statement the snapshot would send, without connecting.

**Taking a snapshot without this project.** The reader is one file,
`src/ontokit/ir/io/sql/catalog_reader.py`, which uses only the standard library and runs
on its own with Python 3.9 or later. Whoever has database access needs that file and
their engine's driver, nothing else:

```bash
python3 catalog_reader.py --engine snowflake --database ANALYTICS --schema PUBLIC --dry-run
uv run --no-project --with snowflake-connector-python==5.2.0 catalog_reader.py --engine snowflake \
    --connection analytics --database ANALYTICS --schema PUBLIC -o analytics.json
uv run --no-project --with "psycopg[binary]==3.3.9" catalog_reader.py --engine postgres \
    --dsn-env SHOP_DSN --schema public -o shop.json
```

The Snowflake connector alone is 7 packages and psycopg 3; the full project with the
Snowflake extra is about 80. `ontokit sql snapshot` runs the same code and validates the
result. To ask someone else for a Snowflake snapshot, send them
[`SNOWFLAKE-SNAPSHOT.md`](SNOWFLAKE-SNAPSHOT.md): it is written for an administrator who
has not seen this project.

| In the catalog | In the graph |
|---|---|
| Table | Entity concept, alias `<engine>:<database>.<schema>.<table>` |
| Column that is not part of an imported foreign key | Attribute concept and a `has_attribute` relation (one-to-one if the column is a key by itself; optional if nullable) |
| Foreign key | `references` relation; `predicate` is its columns |
| Pure join table (two foreign keys covering all its columns, referenced by nothing) | One many-to-many `references` relation named after the table |
| Postgres `INHERITS` | `is_a` |
| Column type | A geometry hypothesis: boolean → direction, declared enum → polytope, number/date/timestamp → linear manifold, time of day → circular manifold, anything else → `untyped` |

### Combining catalogs of the same data

A warehouse copy often declares no keys, while the operational database it is loaded
from enforces them. Import both and the copy's tables get the source's relations:

```bash
uv run ontokit sql import data/ontokit/snapshots/pg.json data/ontokit/snapshots/dw.json \
    --strip-prefix RO_ --strip-prefix DEV_
```

- **Matching.** Tables match when their schema and table names are equal ignoring case,
  so Postgres `public.orders` meets Snowflake `PUBLIC.ORDERS` with no settings. Columns
  match the same way inside a matched table. A matched table is one concept with an
  alias per catalog, so `postgres:shop.public.orders` and
  `snowflake:ANALYTICS.PUBLIC.ORDERS` resolve to the same concept.
- **Nothing is matched by guessing.** `--strip-prefix RO_` ignores a prefix on schema and
  table names; `--schema-map public=RAW_PG` treats two schemas as one. When tables are
  left unmatched, the report suggests the setting that would match them and how many
  tables it would add. Run the import once with no settings to see the suggestions.
- **Each relation says who declares it.** A relation gets one evidence record per
  catalog that declares it. `concepts show` prints, for example,
  `enforced in postgres:shop; declared in snowflake:ANALYTICS, not enforced`. A key
  enforced at the source is a strong hint about the copy, not a guarantee: a copy can lag
  or be filtered.
- **Order matters for names only.** The first snapshot that has a table or column gives
  its concept its id and first label, so list the most authoritative catalog first. Keys
  and column types are taken from whichever catalog knows them: an enum in Postgres stays
  an enum hypothesis even if the copy stores text.
- **The report counts what the merge bought**: tables matched, relations declared by more
  than one catalog, and relations between a catalog's tables that only another catalog
  declares. It also lists tables found in one catalog only, and tables left unmerged
  because two tables of one catalog would take the same name (`ORDERS` and `RO_ORDERS`
  with `--strip-prefix RO_`; the unprefixed one is merged).
- **Snapshots of one database taken schema by schema** can be imported together; a
  foreign key that crosses schemas then resolves.

Things to know before trusting a seeded graph:

- **Joins and types are kept.** A relation records the tables and columns to join on in
  each catalog that has them, in that catalog's spelling. An attribute records its column
  and data type in each catalog, and a declared enum its values.
- **Declared is not checked.** Each `references` and `is_a` relation has an L0 evidence
  record with metric `enforced`: 1 if the engine guarantees it for every row, 0 if it is
  only declared. Snowflake does not enforce primary, unique or foreign keys on standard
  tables, so there every relation is 0 (its `RELY` flag is kept as `secondary["rely"]`).
  Postgres enforces its keys, except ones marked `NOT VALID` or `NOT ENFORCED`. Nothing
  in this slice tests a relation against the data.
- **A shared primary key is not read as subtyping.** A table whose primary key is also a
  foreign key may be a subtype (`trucks` of `vehicles`) or an extension (`user_settings`
  of `users`); the catalog cannot say which. The import lists these as
  `subtype_candidates`; `--shared-pk-is-a` adds an `is_a` for each, marked as a guess.
- **The geometry types are hypotheses** for later phases to test in models, not
  findings. Each column is its own concept: `customers.created_at` and
  `orders.created_at` are not merged.
- **The import report says what could not be used**: foreign keys to tables outside the
  snapshot, tables with no keys at all, skipped views. A schema with few declared keys
  gives a thin graph, and the report is how to tell.
- **Importing replaces the graph.** A catalog changes, so the graph is rebuilt from each
  snapshot. Concept and relation ids derive from names and survive a new snapshot.
- **What was run where.** The standalone file: in the tests, from a copy in an empty
  folder with this project blocked, and by hand on Python 3.9 and 3.11 to 3.14. DuckDB:
  in the tests. Postgres: against a local PostgreSQL 14
  (`tests/ontokit/test_sql_postgres.py`, which starts a throwaway server and is skipped
  where it cannot); the `NOT ENFORCED` path of newer servers has not been run. Snowflake:
  **never run against a live account**, only against canned rows. Snowflake documents no
  tabular source for the columns of foreign and unique keys; the extractor uses the
  undocumented `SHOW IMPORTED KEYS` and `SHOW UNIQUE KEYS`, and if either is unavailable
  it records foreign keys between tables without their columns and says so in the
  snapshot's `notes`.

## Using a seeded graph in an LLM session (`ontokit context`)

A graph in a store does nothing for a model until it is put in front of one. This turns
a database-seeded graph into two things a session can use, for one preferred catalog
(the one the session will query):

- **A data map**: a short Markdown document with every table, what it holds, its columns
  and how it joins. It is cut to a token budget, dropping detail in steps: columns with
  types, then column names, then joins only, then a bare list of tables.
- **Four lookup tools**, served over MCP, for what the map leaves out:

  | Tool | What it answers |
  |---|---|
  | `data_map` | The overview. Its description tells the model to call it first. |
  | `find` | Which table or column a word refers to, by name, definition or allowed value |
  | `describe` | One table in full: columns, data types, allowed values, every join with its ON conditions |
  | `join_path` | How to join two tables: every shortest chain of declared relations, with ON conditions, which steps multiply rows, and who enforces each key |

```bash
uv run ontokit context pack -g sql-postgres-snowflake-shop --prefer snowflake -o data/ontokit/context/map.md
uv run ontokit context join orders customers -g sql-postgres-snowflake-shop     # the lookups, from the shell
uv run ontokit context desktop-config -g sql-postgres-snowflake-shop --prefer snowflake
```

### Claude Desktop

1. Build the graph (`ontokit sql import ...`) and run `uv sync` once in this folder.
2. Run `ontokit context desktop-config -g <graph> --prefer snowflake`. It prints an
   `mcpServers` entry with absolute paths.
3. In Claude Desktop open **Settings**, then **Developer**, then **Edit Config**, and add
   the entry to `claude_desktop_config.json` (on macOS it is in
   `~/Library/Application Support/Claude/`). Merge it into any `mcpServers` already there.
4. Quit Claude Desktop completely and start it again. The four tools appear under the
   server's name. If they do not, the server's errors are in
   `~/Library/Logs/Claude/mcp-server-<name>.log`.

A re-import of the same graph is picked up without restarting. If your plan has Projects,
you can also upload the file written by `context pack` as project knowledge, so the map
is present in every chat of that project without a tool call.

Things to know:

- **`--prefer` chooses whose names are shown.** With Postgres and Snowflake merged, pass
  `--prefer snowflake` so that tables and columns are spelled as the session will query
  them. A table that exists only in the other catalog is shown with a note.
- **Every join says how far to trust it**: `enforced in postgres:shop`, or
  `declared in snowflake:ANALYTICS, not enforced`. The tool descriptions ask the model
  to say so. Nothing in the map was checked against the data.
- **Two tables can be joined in more than one way** (`orders` to `addresses` by billing
  or by shipping address). `join_path` returns each and says they differ.
- **It teaches structure, not meaning.** The only definitions are the comments in the
  catalogs, and the only allowed values are those of declared enums. A column called
  `cust_ltv_usd` with no comment is still unexplained.
- **The map names your tables and columns**; keep it under `data/` (git-ignored).
- **What was run.** The server was started as a subprocess and driven over stdio with the
  MCP client library, in the tests. It has **not** been run inside Claude Desktop, and
  whether it improves a model's answers has not been measured.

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
  The version is `0.3.0` (join columns, stored columns and enum values); rebuild older
  graphs by importing again.
- The database import reads declarations only: no row statistics, no inferred keys, no
  merging of same-named columns across tables, no enum values or check constraints as
  concepts. Catalogs are matched by exact name after the stated prefixes and schema
  equivalences: a renamed table or column is not recognised.
- Tolerances, phases and hardware tiers in `targets.yaml` are our estimates.

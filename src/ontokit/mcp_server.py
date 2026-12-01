"""MCP server exposing the concept store and bench registry to agents (stdio).
Start with `ontokit mcp`.

Activation caching is deliberately not a tool: loading a multi-gigabyte model inside a
blocking stdio call is the wrong shape. Run `ontokit cache` (or the Python API) instead.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import api

INSTRUCTIONS = """\
Browse and extend the ontokit concept store: concept graphs whose concepts are grounded
in language-model internals and carry tested evidence.
Typical flow: `list_graphs`, then `list_concepts` (filter with `query`), then
`show_concept` for one concept's neighbours, groundings and evidence.
Concepts have opaque ids (`c_...`); external names are aliases such as `wn30:dog.n.01`,
and `show_concept` accepts either.
Evidence is reported per rung (L0 proposed, L1 decodable, L2 structured, L3 causal
suppression, L4 causal targeting, L5 robust, L6 transferable). Rungs are independent:
a concept can be decodable and not causal. `untested` means no result exists, not a
negative result; `refuted` means a test failed to beat its controls.
`import_wordnet_subtree` adds a WordNet 3.0 subtree (needs `make wordnet` once).
Graphs named `sql-...` were seeded from a database catalog (`ontokit sql`): tables are
entity concepts and columns attribute concepts, with aliases such as
`postgres:shop.public.orders`. A graph built from several catalogs of the same data
gives a matched table one concept with an alias per catalog. `show_concept` lists their
`relations`: `has_attribute` and `references` (a foreign key). `declared` names each
catalog that declares the relation and whether that engine enforces it; `enforced: false`
means no catalog checks it, as on standard Snowflake tables. These relations are L0
proposals read from schemas; nothing has tested them against the data.
`list_bench_targets` lists the published results the toolkit must reproduce.
"""

server = MCPServer("ontokit", instructions=INSTRUCTIONS)


@server.tool()
def list_graphs() -> list[dict]:
    """Stored concept graphs with record counts and content hashes."""
    return api.list_graphs()


@server.tool()
def list_concepts(graph: str, limit: int = 50, query: str | None = None) -> dict:
    """Concepts in a graph: id, first label, aliases, type and number of groundings.
    `query` filters by a case-insensitive substring of any label or alias."""
    return api.list_concepts(graph, limit=min(limit, 500), query=query)


@server.tool()
def show_concept(graph: str, concept: str) -> dict:
    """One concept by id or alias (`wn30:dog.n.01`): labels, definition, parents and
    children, attribute and reference relations in both directions, groundings (model,
    locus, estimator), evidence records with their computed status, and the per-rung
    evidence profile."""
    return api.show_concept(graph, concept)


@server.tool()
def import_wordnet_subtree(root: str, graph: str | None = None, max_depth: int | None = None) -> dict:
    """Import the WordNet 3.0 subtree under a synset (e.g. `feline.n.01`) into a stored
    graph as hierarchy-node concepts with is_a relations. Idempotent. `max_depth` limits
    how many levels below the root are taken."""
    return api.import_wordnet(root, graph=graph, max_depth=max_depth)


@server.tool()
def list_bench_targets(phase: str | None = None, module: str | None = None) -> list[dict]:
    """Reproduction targets: dataset, expected metrics with tolerances, corpus refs, and
    whether an implementation exists yet. Filter by roadmap `phase` (P1..P6) or plan
    `module` (e.g. G-5)."""
    return api.list_bench_targets(phase=phase, module=module)


def main() -> None:
    server.run("stdio")

"""MCP server that gives an LLM session a map of a database (stdio). Start with
`ontokit context serve --graph NAME`; `ontokit context desktop-config` prints the entry
for Claude Desktop.

Separate from `ontokit.mcp_server`, which serves the research store: a session about
company data needs four tools worded for that job, not evidence rungs and benchmarks.

The guidance a model needs is in the tool descriptions, because tools are what a client
reliably shows the model; a server's `instructions` may or may not reach it.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .datacontext import DEFAULT_BUDGET, DataModel
from .ir import store

INSTRUCTIONS = """\
A map of the organisation's database: its tables, columns, allowed values and how tables
join. Call `data_map` first in any conversation about this data, then `find`, `describe`
and `join_path` for detail. Use the exact table and column names these tools return.
The map is built from database catalogs. It records declared structure, not row data,
and nothing in it was checked against the data: say so when a join is marked as declared
but not enforced.
"""


def build_server(graph: str, *, prefer: str | None = None, budget: int = DEFAULT_BUDGET) -> MCPServer:
    """A server bound to one stored graph. The graph is re-read when it changes on disk,
    so a new import is picked up without restarting the client."""
    cache: dict = {}

    def model() -> DataModel:
        digest = store.read_manifest(graph)["graph_sha256"]
        if cache.get("digest") != digest:
            cache.update(digest=digest, model=DataModel(store.load(graph), prefer=prefer))
        return cache["model"]

    model()  # fail at start-up, not on the first call, if the graph is missing or unsuitable
    server = MCPServer("data-map", instructions=INSTRUCTIONS)

    @server.tool()
    def data_map() -> str:
        """An overview of the organisation's database: every table, what it holds, its
        columns and how it joins to other tables. CALL THIS FIRST in any conversation about
        the organisation's data, tables, metrics or SQL, before answering or writing a
        query, and use the exact table and column names it gives. It is built from the
        database catalogs (structure only, never row data). If the database is large the
        overview is shortened; use `find` and `describe` for what it leaves out."""
        try:
            return model().data_map(budget)[0]
        except Exception as exc:  # noqa: BLE001 - tell the model, do not fail the call
            return f"The data map is unavailable: {exc}"

    @server.tool()
    def find(query: str, limit: int = 10) -> list[dict]:
        """Search tables and columns by a word or phrase from their names, definitions or
        allowed values, e.g. "customer email", "shipped", "lifetime value". Use it when a
        business term does not obviously match a table in `data_map`, or to find which
        table holds a column. Returns the best matches with their exact names."""
        try:
            return model().find(query, limit=min(max(limit, 1), 50))
        except Exception as exc:  # noqa: BLE001
            return [{"error": str(exc)}]

    @server.tool()
    def describe(table: str) -> dict:
        """Everything recorded about one table: its columns with data types, allowed
        values and definitions, and every join to and from it with the exact ON
        conditions. `table` may be a full name (`DB.SCHEMA.TABLE`), a bare table name or
        the table's label from `data_map`; case is ignored. Each join says whether a
        database enforces the key or only declares it."""
        try:
            return model().describe(table)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    @server.tool()
    def join_path(from_table: str, to_table: str) -> dict:
        """How to join two tables: every shortest chain of declared relations between
        them, with the exact ON conditions for each step. Use it before writing a query
        that joins tables, instead of guessing key columns. When it returns more than one
        path they mean different things (for example a billing and a shipping address):
        choose by the columns, or ask the user. A step marked `multiplies_rows` joins one
        row to many, so aggregate before or after it deliberately."""
        try:
            return model().join_path(from_table, to_table)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    return server


def main(graph: str, *, prefer: str | None = None, budget: int = DEFAULT_BUDGET) -> None:
    build_server(graph, prefer=prefer, budget=budget).run("stdio")

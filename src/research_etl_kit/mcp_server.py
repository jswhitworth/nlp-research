"""MCP server exposing corpus search to agents (stdio). Start with `research-etl-kit mcp`."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import search as s

INSTRUCTIONS = """\
Search the processed research corpus (the papers and articles in this repo's reading list).
Typical flow: `search` for a topic, then `get_section` on the most relevant refs to read
the full text. Cite findings as `<doc id>#<section number>` refs. Use `list_documents` to
see what is in the corpus and `get_outline` to see one document's sections.
Search is keyword-based (BM25 with stemming): use the field's own terms, and put exact
phrases in double quotes, e.g. "linear representation hypothesis".
"""

server = MCPServer("research", instructions=INSTRUCTIONS)


@server.tool()
def search(query: str, limit: int = 10, thread: str | None = None,
           doc_ids: list[str] | None = None) -> list[dict]:
    """Find the sections most relevant to a query, best first.

    Each hit has a `ref` (`<doc id>#<section number>`), document title, thread, section
    heading path, a snippet with matches in **bold**, and a BM25 score. All terms are
    required; if nothing matches, any term counts. Filter with `thread` (e.g.
    "01-concept-geometry") or `doc_ids`.
    """
    return s.hits_as_dicts(s.search(query, limit=min(limit, 50), thread=thread, doc_ids=doc_ids))


@server.tool()
def get_section(ref: str) -> dict:
    """Full text of one section, by the `<doc id>#<section number>` ref that search returns."""
    doc_id, n = s.parse_ref(ref)
    return s.get_section(doc_id, n)


@server.tool()
def get_outline(doc_id: str) -> dict:
    """A document's metadata and numbered section list (heading, level, word count)."""
    return s.outline(doc_id)


@server.tool()
def list_documents(thread: str | None = None) -> list[dict]:
    """Every document in the corpus (id, title, authors, thread, venue/year, URL, words)."""
    return s.list_documents(thread)


def main() -> None:
    server.run("stdio")

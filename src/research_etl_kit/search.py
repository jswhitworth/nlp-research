"""Full-text search over data/processed/ (SQLite FTS5, BM25 ranking).

The index is derived data: `build()` recreates data/index.db from the processed JSON
documents in about a second, so it is never edited in place. Each row is a passage of
one section; long sections are split at paragraph boundaries so snippets and ranking
stay local. Results point at sections as `<doc id>#<section number>`, which is what
agents should cite and what `get_section` takes.

This module is the storage-independent interface used by the CLI and the MCP server
(list_documents, outline, search, get_section). A different backend can replace it
without changing what callers see.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from .paths import DATA_DIR, PROCESSED

INDEX_DB = DATA_DIR / "index.db"
INDEX_MD = PROCESSED / "INDEX.md"
PASSAGE_WORDS = 350  # target passage size when splitting long sections
SCHEMA_VERSION = "1"
OUTLINE_MAX = 40  # sections listed per document in INDEX.md


@dataclass
class Hit:
    ref: str  # "<doc id>#<section number>"
    doc_id: str
    title: str
    thread: str
    section: int
    heading: str  # heading path, e.g. "The Linear Representation Hypothesis > Concepts"
    snippet: str
    score: float


# ---------------------------------------------------------------- building


def clean_heading(h: str) -> str:
    """Drop Markdown emphasis that PDF extractors leave in headings."""
    return " ".join(re.sub(r"[*_`]+", "", h).split())


def _heading_paths(sections: list[dict]) -> list[str]:
    """Join each section's heading with its ancestors'. Level 1 (the title) is left out."""
    stack: list[tuple[int, str]] = []
    paths = []
    for s in sections:
        while stack and stack[-1][0] >= s["level"]:
            stack.pop()
        stack.append((s["level"], clean_heading(s["heading"])))
        paths.append(" > ".join(h for lvl, h in stack if lvl > 1 and h) or clean_heading(s["heading"]))
    return paths


def _passages(text: str, target: int = PASSAGE_WORDS) -> list[str]:
    """Split text into passages of roughly `target` words at blank lines."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur, n = [], [], 0
    for p in paras:
        w = len(p.split())
        if cur and n + w > target:
            out.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        out.append("\n\n".join(cur))
    return out


def _documents(processed: Path) -> list[dict]:
    # Top-level <id>.json files hold each resource's primary text; per-extractor
    # versions live in subdirectories and are not indexed.
    return [json.loads(p.read_text()) for p in sorted(processed.glob("*.json"))]


def build(processed: Path = PROCESSED, db_path: Path = INDEX_DB, index_md: Path | None = INDEX_MD) -> dict:
    """Recreate the search index (and INDEX.md) from processed documents."""
    docs = _documents(processed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(
        """
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE documents(id TEXT PRIMARY KEY, title TEXT, authors TEXT, thread TEXT,
            venue_year TEXT, source_url TEXT, extractor TEXT, words INT, flags TEXT);
        CREATE TABLE sections(doc_id TEXT, n INT, level INT, heading TEXT, path TEXT, text TEXT,
            words INT, PRIMARY KEY(doc_id, n));
        CREATE VIRTUAL TABLE passages USING fts5(
            title, heading, body, doc_id UNINDEXED, thread UNINDEXED, n UNINDEXED,
            tokenize = 'porter unicode61');
        """
    )
    n_sections = n_passages = 0
    for d in docs:
        q = d["quality"]
        con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                    (d["id"], d["title"], ", ".join(d["authors"]), d["thread"], d["venue_year"],
                     d["source_url"], d["extractor"], q["words"], " ".join(q["flags"])))
        paths = _heading_paths(d["sections"])
        for n, (s, path) in enumerate(zip(d["sections"], paths)):
            text = s["text"].strip()
            con.execute("INSERT INTO sections VALUES (?,?,?,?,?,?,?)",
                        (d["id"], n, s["level"], s["heading"], path, text, len(text.split())))
            n_sections += 1
            for passage in _passages(text) or [""]:
                if not passage and not path:
                    continue
                con.execute("INSERT INTO passages VALUES (?,?,?,?,?,?)",
                            (d["title"], path, passage, d["id"], d["thread"], n))
                n_passages += 1
    con.executemany("INSERT INTO meta VALUES (?,?)",
                    [("schema", SCHEMA_VERSION), ("documents", str(len(docs)))])
    con.commit()
    con.close()
    tmp.replace(db_path)
    if index_md is not None:
        write_index_md(docs, index_md)
    return {"documents": len(docs), "sections": n_sections, "passages": n_passages, "db": str(db_path)}


def _outline_levels(sections: list[dict]) -> set[int]:
    """The two shallowest heading levels below the title (levels differ by extractor)."""
    body = sections[1:] if sections and sections[0]["level"] == 1 else sections
    return set(sorted({s["level"] for s in body})[:2])


def write_index_md(docs: list[dict], path: Path) -> Path:
    """A map of the corpus for agents that browse files: one entry per document."""
    lines = [
        "# Processed corpus index",
        "",
        "Generated by `research-etl-kit index`; do not edit. Each document's primary text is",
        "`<id>.md` (or `<id>.json` with sections, references and quality data) in this folder.",
        "Search it with `research-etl-kit search \"…\"` or the `research` MCP server.",
        "Section numbers below match the `<id>#<n>` references that search returns.",
        "",
    ]
    by_thread: dict[str, list[dict]] = {}
    for d in docs:
        by_thread.setdefault(d["thread"], []).append(d)
    for thread in sorted(by_thread):
        lines += [f"## {thread}", ""]
        for d in by_thread[thread]:
            q = d["quality"]
            authors = ", ".join(d["authors"]) or "unknown authors"
            flags = f"; flags: {' '.join(q['flags'])}" if q["flags"] else ""
            lines.append(f"### `{d['id']}`: {d['title']}")
            lines.append(f"{authors} ({d['venue_year']}). {q['words']:,} words via {d['extractor']}{flags}. "
                         f"<{d['source_url']}>")
            lines.append("")
            levels = _outline_levels(d["sections"])
            outline = [f"{n}. {clean_heading(s['heading'])}" for n, s in enumerate(d["sections"])
                       if n > 0 and s["level"] in levels and clean_heading(s["heading"])]
            if len(outline) > OUTLINE_MAX:
                more = len(outline) - OUTLINE_MAX
                outline = outline[:OUTLINE_MAX] + [f"… {more} more (research-etl-kit outline {d['id']})"]
            if outline:
                lines.append("Sections: " + " · ".join(outline))
                lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------- querying


def is_stale(processed: Path = PROCESSED, db_path: Path = INDEX_DB) -> bool:
    if not db_path.exists():
        return True
    newest = max((p.stat().st_mtime for p in processed.glob("*.json")), default=0)
    return newest > db_path.stat().st_mtime


def connect(db_path: Path = INDEX_DB, rebuild_if_stale: bool = True) -> sqlite3.Connection:
    if rebuild_if_stale and is_stale(db_path=db_path):
        if not PROCESSED.exists():
            raise FileNotFoundError("No processed documents yet. Run `make all` (fetch + extract) first.")
        build(db_path=db_path)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


TOKEN = re.compile(r'"[^"]+"|[^\s"]+')


def to_match(query: str, mode: str = "all") -> str:
    """Turn free text into a safe FTS5 query. "Quoted phrases" stay phrases.

    mode="all" requires every term; mode="any" requires at least one.
    """
    terms = []
    for tok in TOKEN.findall(query):
        if tok.startswith('"'):
            words = re.findall(r"\w+", tok)
            if words:
                terms.append('"' + " ".join(words) + '"')
        else:
            words = re.findall(r"\w+", tok)
            # Hyphenated or dotted tokens (e.g. "chain-of-thought") become a phrase.
            if len(words) > 1:
                terms.append('"' + " ".join(words) + '"')
            elif words:
                terms.append(f'"{words[0]}"')
    return (" AND " if mode == "all" else " OR ").join(terms)


def search(query: str, limit: int = 10, thread: str | None = None, doc_ids: list[str] | None = None,
           con: sqlite3.Connection | None = None) -> list[Hit]:
    """Ranked sections for a free-text query; one hit per section (its best passage).

    Requires all terms first; if nothing matches, falls back to any term.
    """
    con = con or connect()
    for mode in ("all", "any"):
        match = to_match(query, mode)
        if not match:
            return []
        where, params = ["passages MATCH ?"], [match]
        if thread:
            where.append("thread = ?")
            params.append(thread)
        if doc_ids:
            where.append(f"doc_id IN ({','.join('?' * len(doc_ids))})")
            params += doc_ids
        # Column weights: title 2, heading 4, body 1. bm25() is lower-is-better.
        rows = con.execute(
            f"""SELECT doc_id, n, title, thread, heading,
                       snippet(passages, 2, '**', '**', ' … ', 24) AS snip,
                       bm25(passages, 2.0, 4.0, 1.0) AS score
                FROM passages WHERE {' AND '.join(where)}
                ORDER BY score LIMIT ?""",
            [*params, limit * 8],
        ).fetchall()
        if rows:
            break
    hits, seen = [], set()
    for r in rows:
        key = (r["doc_id"], r["n"])
        if key in seen:
            continue
        seen.add(key)
        hits.append(Hit(ref=f"{r['doc_id']}#{r['n']}", doc_id=r["doc_id"], title=r["title"],
                        thread=r["thread"], section=int(r["n"]), heading=r["heading"],
                        snippet=" ".join(r["snip"].split()), score=round(-r["score"], 3)))
        if len(hits) >= limit:
            break
    return hits


def parse_ref(ref: str) -> tuple[str, int]:
    doc_id, _, n = ref.partition("#")
    if not n.isdigit():
        raise ValueError(f"Expected '<doc id>#<section number>', got {ref!r}")
    return doc_id, int(n)


def get_section(doc_id: str, n: int, con: sqlite3.Connection | None = None) -> dict:
    con = con or connect()
    row = con.execute("SELECT * FROM sections WHERE doc_id = ? AND n = ?", (doc_id, n)).fetchone()
    if row is None:
        raise KeyError(f"No section {doc_id}#{n}")
    doc = con.execute("SELECT title, source_url FROM documents WHERE id = ?", (doc_id,)).fetchone()
    count = con.execute("SELECT count(*) FROM sections WHERE doc_id = ?", (doc_id,)).fetchone()[0]
    return {"ref": f"{doc_id}#{n}", "doc_id": doc_id, "title": doc["title"], "source_url": doc["source_url"],
            "section": n, "of_sections": count, "heading": row["path"], "words": row["words"],
            "text": row["text"]}


def list_documents(thread: str | None = None, con: sqlite3.Connection | None = None) -> list[dict]:
    con = con or connect()
    sql = "SELECT * FROM documents" + (" WHERE thread = ?" if thread else "") + " ORDER BY thread, id"
    return [dict(r) for r in con.execute(sql, (thread,) if thread else ())]


def outline(doc_id: str, con: sqlite3.Connection | None = None) -> dict:
    con = con or connect()
    doc = con.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if doc is None:
        raise KeyError(f"No document {doc_id!r}")
    secs = con.execute("SELECT n, level, heading, words FROM sections WHERE doc_id = ? ORDER BY n",
                       (doc_id,)).fetchall()
    return {**dict(doc), "sections": [{**dict(s), "heading": clean_heading(s["heading"])} for s in secs]}


def hits_as_dicts(hits: list[Hit]) -> list[dict]:
    return [asdict(h) for h in hits]

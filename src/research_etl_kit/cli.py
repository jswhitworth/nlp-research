"""Command line: research-etl-kit doctor | fetch | resolve | extract | index | search | outline | section | mcp | status."""

from __future__ import annotations

import json
from typing import Annotated, Optional

import typer

from . import manifest
from .fetch import client, fetch_entry
from .paths import PROCESSED, REPORTS, raw_dir
from .pipeline import compare_report, extract_entry, write_status

app = typer.Typer(no_args_is_help=True, help="Ingest research resources into LLM-ready text.")

Ids = Annotated[Optional[list[str]], typer.Argument(help="Manifest ids (default: all)")]
Thread = Annotated[Optional[str], typer.Option(help="Only entries in this thread")]


@app.command()
def fetch(ids: Ids = None, thread: Thread = None, force: bool = False) -> None:
    """Download raw sources into data/raw/<id>/."""
    entries = manifest.select(manifest.load(), ids, thread)
    rows = []
    with client() as c:
        for e in entries:
            r = fetch_entry(e, c, force=force)
            status = "ok" if not r.errors else "ERR"
            typer.echo(f"[{status}] {e.id}: {', '.join(r.files) or '-'} {r.errors or ''}")
            rows.append({"id": e.id, "fetched": " ".join(r.files), "fetch_errors": json.dumps(r.errors) if r.errors else ""})
    write_status(rows)


@app.command()
def resolve(ids: Ids = None, all_types: bool = typer.Option(False, help="Also check arXiv entries")) -> None:
    """Look for arXiv versions of non-arXiv resources (suggestions only)."""
    from .resolve import resolve as run

    entries = [e for e in manifest.select(manifest.load(), ids)
               if all_types or e.source_type in ("pdf", "doi", "repository", "web")]
    report = {}
    with client() as c:
        for e in entries:
            cands = run(e, c)
            report[e.id] = [vars(x) for x in cands]
            best = cands[0] if cands else None
            hit = best and best.arxiv_id and best.score >= 90
            typer.echo(f"{'MATCH' if hit else 'none '} {e.id}: " + (f"{best.arxiv_id} ({best.score:.0f}) {best.title}" if best else ""))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "alternates.json").write_text(json.dumps(report, indent=2))
    typer.echo(f"Details: {REPORTS / 'alternates.json'}")


@app.command()
def extract(ids: Ids = None, thread: Thread = None,
            only: Annotated[Optional[list[str]], typer.Option(help="Extractor names to run")] = None) -> None:
    """Run all available extractors; write data/processed/<id>/ and pick a primary."""
    entries = [e for e in manifest.select(manifest.load(), ids, thread) if raw_dir(e.id).exists()]
    outcomes, rows = [], []
    for e in entries:
        o = extract_entry(e, only)
        outcomes.append(o)
        p = o.docs.get(o.primary) if o.primary else None
        typer.echo(f"{e.id}: primary={o.primary} ran={list(o.docs)} errors={list(o.errors)}")
        rows.append({"id": e.id, "extractors": " ".join(o.docs), "primary": o.primary or "",
                     "flags": " ".join(p.quality.flags) if p else "", "words": p.quality.words if p else 0,
                     "extract_errors": json.dumps(o.errors) if o.errors else ""})
    write_status(rows)
    typer.echo(f"Report: {compare_report(outcomes)}")
    from . import search as corpus

    stats = corpus.build()
    typer.echo(f"Search index: {stats['documents']} documents, {stats['passages']} passages")


@app.command()
def doctor(offline: bool = typer.Option(False, help="Skip the network check")) -> None:
    """Check that the toolkit's dependencies are installed and working."""
    import importlib.util
    import os
    import sys

    from .extract import _pandoc
    from .paths import DATA_DIR

    failed = False

    def report(ok: bool | None, name: str, detail: str) -> None:
        mark = {True: "ok  ", False: "FAIL", None: "--  "}[ok]
        typer.echo(f"[{mark}] {name}: {detail}")

    report(True, "python", sys.version.split()[0])
    try:
        path, ver = _pandoc.binary()
        report(True, "pandoc", f"{ver} ({path})")
    except RuntimeError as exc:
        failed = True
        report(False, "pandoc", f"{exc}")

    for extra in ("docling", "marker"):
        has = importlib.util.find_spec(extra) is not None
        report(True if has else None, extra,
               "installed" if has else f"optional, not installed (uv sync --extra {extra})")

    grobid = os.environ.get("RESEARCH_ETL_KIT_GROBID_URL")
    if not grobid:
        report(None, "grobid", "optional, RESEARCH_ETL_KIT_GROBID_URL not set")
    else:
        import httpx

        try:
            httpx.get(f"{grobid.rstrip('/')}/api/isalive", timeout=5).raise_for_status()
            report(True, "grobid", grobid)
        except httpx.HTTPError as exc:
            report(False, "grobid", f"{grobid} not reachable ({exc.__class__.__name__})")

    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        probe = DATA_DIR / ".write-test"
        probe.write_text("")
        probe.unlink()
        report(True, "data dir", str(DATA_DIR))
    except OSError as exc:
        failed = True
        report(False, "data dir", f"{DATA_DIR} not writable ({exc})")

    if offline:
        report(None, "network", "skipped")
    else:
        with client() as c:
            try:
                c.head("https://arxiv.org/", timeout=10)
                report(True, "network", "arxiv.org reachable")
            except Exception as exc:  # noqa: BLE001 - any failure means no network
                failed = True
                report(False, "network", f"arxiv.org not reachable ({exc.__class__.__name__})")

    typer.echo("All required checks passed." if not failed else "Fix the FAIL items above.")
    raise typer.Exit(1 if failed else 0)


@app.command()
def index() -> None:
    """Rebuild the search index (data/index.db) and data/processed/INDEX.md."""
    from . import search as corpus

    stats = corpus.build()
    typer.echo(f"Indexed {stats['documents']} documents, {stats['sections']} sections, "
               f"{stats['passages']} passages -> {stats['db']}")
    typer.echo(f"Corpus map: {corpus.INDEX_MD}")


@app.command()
def search(query: Annotated[str, typer.Argument(help='Keywords; "quote exact phrases"')],
           limit: Annotated[int, typer.Option("-k", "--limit")] = 10, thread: Thread = None,
           doc: Annotated[Optional[list[str]], typer.Option(help="Only these document ids")] = None,
           as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Search the processed corpus; prints <id>#<section> refs for `section`."""
    from . import search as corpus

    hits = corpus.search(query, limit=limit, thread=thread, doc_ids=doc)
    if as_json:
        typer.echo(json.dumps(corpus.hits_as_dicts(hits), indent=2, ensure_ascii=False))
        return
    if not hits:
        typer.echo("No matches.")
    for h in hits:
        typer.echo(f"{h.ref}  [{h.score}]  {h.title}\n    § {h.heading}\n    {h.snippet}\n")


@app.command()
def section(ref: Annotated[str, typer.Argument(help="<doc id>#<section number>, as printed by search")]) -> None:
    """Print one section's full text."""
    from . import search as corpus

    s = corpus.get_section(*corpus.parse_ref(ref))
    typer.echo(f"# {s['title']}\n## {s['heading']}  ({s['ref']}, {s['words']} words)\n\n{s['text']}")


@app.command()
def outline(doc_id: str) -> None:
    """List a document's numbered sections (use with `section <id>#<n>`)."""
    from . import search as corpus

    o = corpus.outline(doc_id)
    typer.echo(f"{o['title']} ({o['id']}, {o['words']:,} words)")
    for s in o["sections"]:
        typer.echo(f"{s['n']:>4}  {'  ' * max(s['level'] - 1, 0)}{s['heading']}  ({s['words']} words)")


@app.command()
def mcp() -> None:
    """Run the corpus-search MCP server on stdio (configured in .mcp.json)."""
    from .mcp_server import main

    main()


@app.command()
def status() -> None:
    """Print data/reports/status.csv."""
    p = REPORTS / "status.csv"
    typer.echo(p.read_text() if p.exists() else "No status yet; run `research-etl-kit fetch`.")
    typer.echo(f"Processed docs: {len(list(PROCESSED.glob('*.json')))}")


if __name__ == "__main__":
    app()

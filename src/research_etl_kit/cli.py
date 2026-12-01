"""Command line: research-etl-kit fetch | resolve | extract | compare | status."""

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


@app.command()
def status() -> None:
    """Print data/reports/status.csv."""
    p = REPORTS / "status.csv"
    typer.echo(p.read_text() if p.exists() else "No status yet; run `research-etl-kit fetch`.")
    typer.echo(f"Processed docs: {len(list(PROCESSED.glob('*.json')))}")


if __name__ == "__main__":
    app()

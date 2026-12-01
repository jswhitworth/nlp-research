"""Load resources/manifest.csv."""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel

from .paths import MANIFEST


class Entry(BaseModel):
    id: str
    thread: str
    title: str
    authors: str = ""
    venue_year: str = ""
    source_type: str  # arxiv | pdf | doi | web | github | repository
    source_id: str = ""
    url: str
    fetch_url: str = ""


def load(path: Path = MANIFEST) -> list[Entry]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Entry(**row) for row in csv.DictReader(f)]


def select(entries: list[Entry], ids: list[str] | None, thread: str | None = None) -> list[Entry]:
    out = entries
    if ids:
        known = {e.id for e in entries}
        missing = [i for i in ids if i not in known]
        if missing:
            raise SystemExit(f"Unknown ids: {', '.join(missing)}")
        out = [e for e in out if e.id in ids]
    if thread:
        out = [e for e in out if e.thread == thread]
    return out

"""Web pages and plain Markdown."""

from __future__ import annotations

import importlib.metadata as md
import time
from pathlib import Path

import lxml.html
import trafilatura

from . import Extraction, _pandoc

MAIN = ("//d-article", "//article", "//main", "//*[@role='main']")


def extract(raw: Path, work: Path) -> Extraction | None:
    page = raw / "page.html"
    if not page.exists():
        return None
    t0 = time.perf_counter()
    text = trafilatura.extract(
        page.read_text(errors="ignore"), output_format="markdown",
        include_tables=True, include_links=True, include_formatting=True, favor_recall=True,
    )
    if not text:
        return None
    return Extraction("trafilatura", f"trafilatura {md.version('trafilatura')}", "web", "page.html", text,
                      seconds=time.perf_counter() - t0)


def passthrough(raw: Path, work: Path) -> Extraction | None:
    p = raw / "README.md"
    if not p.exists():
        return None
    return Extraction("markdown", "passthrough", "markdown", "README.md", p.read_text(errors="ignore"))


def pandoc_article(raw: Path, work: Path) -> Extraction | None:
    """Structure-preserving path for pages with a clear article element (e.g. Distill-style
    transformer-circuits.pub posts). Falls back to trafilatura when absent."""
    page = raw / "page.html"
    if not page.exists():
        return None
    t0 = time.perf_counter()
    tree = lxml.html.fromstring(page.read_bytes())
    for xp in MAIN:
        found = tree.xpath(xp)
        if found and len(found[0].xpath(".//h1|.//h2|.//h3")) >= 2:
            art = found[0]
            break
    else:
        return None
    for el in art.xpath(".//script|.//style|.//nav|.//footer|.//svg|.//d-footnote-list"):
        el.drop_tree()
    work.mkdir(parents=True, exist_ok=True)
    clean = work / "page.clean.html"
    clean.write_bytes(lxml.html.tostring(art, encoding="utf-8"))
    md = _pandoc.convert(clean, "html", cwd=work)
    return Extraction("web-pandoc", f"pandoc {_pandoc.version()}", "web", "page.html", md,
                      seconds=time.perf_counter() - t0)

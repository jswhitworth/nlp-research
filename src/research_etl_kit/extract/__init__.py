"""Stage 2 extractors. Each turns one raw representation into Markdown.

Every extractor is a function ``(raw_dir, work_dir) -> Extraction | None`` that
returns None when its input is not present. Register new ones in REGISTRY.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..schema import Reference


@dataclass
class Extraction:
    extractor: str
    version: str
    input_format: str
    input_file: str
    markdown: str
    references: list[Reference] = field(default_factory=list)
    seconds: float = 0.0


Extractor = Callable[[Path, Path], "Extraction | None"]


def registry() -> dict[str, Extractor]:
    from . import html, latex, pdf, web

    return {
        "latex-pandoc": latex.extract,
        "arxiv-html-pandoc": html.extract,
        "pymupdf4llm": pdf.pymupdf4llm,
        "docling": pdf.docling,
        "marker": pdf.marker,
        "grobid": pdf.grobid,
        "web-pandoc": web.pandoc_article,
        "trafilatura": web.extract,
        "markdown": web.passthrough,
    }


# Order used to pick the primary text for each document: best fidelity first.
PRIORITY = [
    "latex-pandoc",
    "arxiv-html-pandoc",
    "docling",
    "marker",
    "grobid",
    "pymupdf4llm",
    "web-pandoc",
    "trafilatura",
    "markdown",
]

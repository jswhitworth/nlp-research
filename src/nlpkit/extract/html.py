"""arXiv HTML (LaTeXML output, math as MathML) -> Markdown via pandoc."""

from __future__ import annotations

import time
from pathlib import Path

import lxml.html

from ..schema import Reference
from . import Extraction, _pandoc

DROP = (
    "//header", "//footer", "//nav", "//script", "//style",
    "//*[contains(@class,'ltx_page_header')]", "//*[contains(@class,'ltx_page_footer')]",
    "//*[contains(@class,'ltx_authors')]",
)


def extract(raw: Path, work: Path) -> Extraction | None:
    src = raw / "arxiv.html"
    if not src.exists():
        return None
    t0 = time.perf_counter()
    tree = lxml.html.fromstring(src.read_bytes())
    article = (tree.xpath("//article") or [tree])[0]
    if not article.xpath(".//*[contains(@class,'ltx_para') or contains(@class,'ltx_p')]"):
        return None  # arXiv returned a placeholder page (no HTML rendering)
    refs = [
        Reference(raw=" ".join(li.text_content().split()))
        for li in article.xpath(".//*[contains(@class,'ltx_bibliography')]//li")
    ]
    for xp in DROP:
        for el in article.xpath(xp):
            el.drop_tree()
    work.mkdir(parents=True, exist_ok=True)
    clean = work / "arxiv.clean.html"
    clean.write_bytes(lxml.html.tostring(article, encoding="utf-8"))
    md = _pandoc.convert(clean, "html", cwd=work)
    return Extraction(
        extractor="arxiv-html-pandoc",
        version=f"pandoc {_pandoc.version()}",
        input_format="arxiv-html",
        input_file="arxiv.html",
        markdown=md,
        references=refs,
        seconds=time.perf_counter() - t0,
    )

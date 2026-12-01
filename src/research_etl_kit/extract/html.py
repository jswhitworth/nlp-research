"""arXiv HTML (LaTeXML output, math as MathML) -> Markdown via pandoc."""

from __future__ import annotations

import re
import time
from pathlib import Path

import lxml.etree
import lxml.html

from ..schema import Reference
from . import Extraction, _pandoc

LEAKED_FONT_DECL = re.compile(r'(?:[A-Za-z]+"[0-9A-Fa-f]{2}\s*)+')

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
    data = src.read_bytes()
    if not data.strip():
        return None
    try:
        tree = lxml.html.fromstring(data)
    except lxml.etree.ParserError:  # e.g. "Document is empty" placeholder pages
        return None
    article = (tree.xpath("//article") or [tree])[0]
    if not article.xpath(".//*[contains(@class,'ltx_para') or contains(@class,'ltx_p')]"):
        return None  # arXiv returned a placeholder page (no HTML rendering)
    refs = [
        Reference(raw=" ".join(li.text_content().split()))
        for li in article.xpath(".//*[contains(@class,'ltx_bibliography')]//li")
    ]
    # LaTeXML leaks font declarations as text paragraphs, e.g. 'mathx"30 mathx"38'.
    for para in article.xpath(".//*[contains(@class,'ltx_p')]"):
        if LEAKED_FONT_DECL.fullmatch(para.text_content().strip()):
            para.drop_tree()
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

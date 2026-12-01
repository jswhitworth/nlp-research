"""PDF extractors. Optional ones return None when their package/service is absent."""

from __future__ import annotations

import importlib.metadata as md
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

from ..schema import Reference
from . import Extraction

TEI = "{http://www.tei-c.org/ns/1.0}"


def _pdf(raw: Path) -> Path | None:
    p = raw / "paper.pdf"
    return p if p.exists() else None


def _ver(pkg: str) -> str:
    try:
        return f"{pkg} {md.version(pkg)}"
    except md.PackageNotFoundError:
        return pkg


def pymupdf4llm(raw: Path, work: Path) -> Extraction | None:
    pdf = _pdf(raw)
    if not pdf:
        return None
    import pymupdf4llm as m

    t0 = time.perf_counter()
    text = m.to_markdown(str(pdf), show_progress=False)
    return Extraction("pymupdf4llm", _ver("pymupdf4llm"), "pdf", "paper.pdf", text, seconds=time.perf_counter() - t0)


def docling(raw: Path, work: Path) -> Extraction | None:
    pdf = _pdf(raw)
    if not pdf:
        return None
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        return None
    t0 = time.perf_counter()
    doc = DocumentConverter().convert(str(pdf)).document
    return Extraction("docling", _ver("docling"), "pdf", "paper.pdf", doc.export_to_markdown(), seconds=time.perf_counter() - t0)


def marker(raw: Path, work: Path) -> Extraction | None:
    pdf = _pdf(raw)
    if not pdf:
        return None
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models import create_model_dict
        from marker.output import text_from_rendered
    except ImportError:
        return None
    t0 = time.perf_counter()
    text, _, _ = text_from_rendered(PdfConverter(artifact_dict=create_model_dict())(str(pdf)))
    return Extraction("marker", _ver("marker-pdf"), "pdf", "paper.pdf", text, seconds=time.perf_counter() - t0)


def _tei_text(el: ET.Element) -> str:
    return " ".join("".join(el.itertext()).split())


def grobid(raw: Path, work: Path) -> Extraction | None:
    """Needs a running GROBID server: docker run -p 8070:8070 grobid/grobid:0.8.1
    and RESEARCH_ETL_KIT_GROBID_URL=http://localhost:8070."""
    pdf = _pdf(raw)
    url = os.environ.get("RESEARCH_ETL_KIT_GROBID_URL")
    if not pdf or not url:
        return None
    t0 = time.perf_counter()
    with pdf.open("rb") as f:
        r = httpx.post(f"{url}/api/processFulltextDocument", files={"input": f},
                       data={"consolidateCitations": "0"}, timeout=300)
    r.raise_for_status()
    work.mkdir(parents=True, exist_ok=True)
    (work / "grobid.tei.xml").write_bytes(r.content)
    root = ET.fromstring(r.content)
    parts = []
    title = root.find(f".//{TEI}titleStmt/{TEI}title")
    if title is not None:
        parts.append(f"# {_tei_text(title)}\n")
    abstract = root.find(f".//{TEI}abstract")
    if abstract is not None:
        parts.append(f"## Abstract\n\n{_tei_text(abstract)}\n")
    for div in root.findall(f".//{TEI}body/{TEI}div"):
        head = div.find(f"{TEI}head")
        if head is not None:
            n = head.get("n")
            parts.append(f"## {(n + ' ') if n else ''}{_tei_text(head)}\n")
        for child in div:
            if child.tag in (f"{TEI}p", f"{TEI}formula"):
                parts.append(_tei_text(child) + "\n")
    refs = []
    for b in root.findall(f".//{TEI}listBibl/{TEI}biblStruct"):
        t = b.find(f".//{TEI}title")
        date = b.find(f".//{TEI}date")
        doi = b.find(f".//{TEI}idno[@type='DOI']")
        arx = b.find(f".//{TEI}idno[@type='arXiv']")
        authors = [_tei_text(p) for p in b.findall(f".//{TEI}author/{TEI}persName")]
        refs.append(Reference(
            raw=_tei_text(b), title=_tei_text(t) if t is not None else None, authors=authors,
            year=(date.get("when") or "")[:4] or None if date is not None else None,
            doi=doi.text if doi is not None else None, arxiv_id=arx.text if arx is not None else None,
        ))
    return Extraction("grobid", "grobid", "pdf", "paper.pdf", "\n".join(parts), refs, time.perf_counter() - t0)

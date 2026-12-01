"""Stage 3: turn an Extraction into a normalized Document with quality metrics."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from .extract import Extraction
from .manifest import Entry
from .schema import Document, Quality, Section

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$", re.M)
MATH = re.compile(r"\$\$.+?\$\$|\$[^$\n]+?\$", re.S)


def split_sections(markdown: str) -> list[Section]:
    marks = list(HEADING.finditer(markdown))
    if not marks:
        return [Section(heading="", level=0, text=markdown.strip())]
    sections = []
    if marks[0].start() > 0 and markdown[: marks[0].start()].strip():
        sections.append(Section(heading="", level=0, text=markdown[: marks[0].start()].strip()))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(markdown)
        sections.append(Section(heading=m.group(2), level=len(m.group(1)), text=markdown[m.end():end].strip()))
    return sections


def garbled_ratio(text: str) -> float:
    if not text:
        return 1.0
    bad = sum(
        1 for c in text
        if c == "�" or (unicodedata.category(c) in ("Cc", "Co", "Cs") and c not in "\n\t\r")
    )
    return bad / len(text)


def quality(markdown: str, sections: list[Section], source_type: str) -> Quality:
    words = len(markdown.split())
    q = Quality(
        chars=len(markdown), words=words, sections=len(sections),
        math_spans=len(MATH.findall(markdown)), garbled_ratio=round(garbled_ratio(markdown), 5),
    )
    paperish = source_type in ("arxiv", "pdf", "doi")
    if paperish and words < 1500:
        q.flags.append("short")
    if q.garbled_ratio > 0.002:
        q.flags.append("garbled")
    if paperish and len(sections) < 3:
        q.flags.append("few-sections")
    return q


def build(e: Entry, x: Extraction, raw_sha: str) -> Document:
    text = x.markdown.strip() + "\n"
    # Some templates (e.g. ICML's \\icmltitle) hide the title from pandoc; fall back to the manifest.
    if not text.startswith("# ") and e.source_type in ("arxiv", "pdf", "doi"):
        text = f"# {e.title}\n\n{text}"
    sections = split_sections(text)
    return Document(
        id=e.id, title=e.title,
        authors=[a.strip() for a in e.authors.split(",") if a.strip()],
        thread=e.thread, venue_year=e.venue_year, source_type=e.source_type, source_url=e.url,
        input_format=x.input_format, extractor=x.extractor, extractor_version=x.version,
        markdown=text, sections=sections, references=x.references,
        quality=quality(text, sections, e.source_type),
        content_sha256=hashlib.sha256(text.encode()).hexdigest(), raw_sha256=raw_sha,
    )

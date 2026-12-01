"""arXiv LaTeX source -> Markdown via pandoc. Best fidelity for math."""

from __future__ import annotations

import gzip
import io
import re
import shutil
import tarfile
import time
from pathlib import Path

from ..schema import Reference
from . import Extraction, _pandoc

PREFERRED_NAMES = ("main.tex", "ms.tex", "paper.tex", "arxiv.tex")


def unpack(eprint: Path, dest: Path) -> bool:
    """Unpack an arXiv e-print (tar.gz, single gzipped .tex, or PDF). False if no LaTeX."""
    data = eprint.read_bytes()
    if data.startswith(b"%PDF"):
        return False
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            tar.extractall(dest, filter="data")  # rejects absolute paths, '..', links out
    except tarfile.ReadError:
        if raw.startswith(b"%PDF"):
            return False
        (dest / "main.tex").write_bytes(raw)
    return any(dest.rglob("*.tex"))


# Constructs pandoc's LaTeX reader rejects, rewritten to equivalents it accepts.
# Applied only to our unpacked interim copy, never to data/raw.
SANITIZE = [
    (re.compile(r"\\(?:global|long|protected)(?:\s*\\(?:global|long|protected))*\s*\\(def|edef|gdef)\b"), r"\\\1"),
]


def sanitize(src: Path) -> None:
    for p in src.rglob("*.tex"):
        text = p.read_text(errors="ignore")
        new = text
        for pat, rep in SANITIZE:
            new = pat.sub(rep, new)
        if new != text:
            p.write_text(new)


def find_main(src: Path) -> Path | None:
    cands = []
    for p in src.rglob("*.tex"):
        text = p.read_text(errors="ignore")
        if "\\documentclass" in text:
            score = ("\\begin{document}" in text) * 10 + (p.name in PREFERRED_NAMES) * 5 - len(p.relative_to(src).parts)
            cands.append((score, p))
    return max(cands)[1] if cands else None


def _strip_tex(s: str) -> str:
    s = re.sub(r"\\newblock\s*", " ", s)
    s = re.sub(r"\\(?:emph|textit|textbf|em|it|bf)\b\s*", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", s)
    s = s.replace("{", "").replace("}", "").replace("~", " ")
    return " ".join(s.split())


def bbl_references(src: Path) -> list[Reference]:
    refs: list[Reference] = []
    for bbl in src.rglob("*.bbl"):
        body = bbl.read_text(errors="ignore")
        for item in re.split(r"\\bibitem", body)[1:]:
            item = re.sub(r"^\s*(\[[^\]]*\])?\s*\{[^}]*\}", "", item, count=1)
            item = item.split("\\end{thebibliography}")[0]
            raw = _strip_tex(item)
            if raw:
                m = re.search(r"arXiv[:\s]*(\d{4}\.\d{4,5})", raw)
                y = re.search(r"\b(19|20)\d{2}\b", raw)
                refs.append(Reference(raw=raw, arxiv_id=m.group(1) if m else None, year=y.group(0) if y else None))
    return refs


def extract(raw: Path, work: Path) -> Extraction | None:
    eprint = raw / "eprint.bin"
    if not eprint.exists():
        return None
    t0 = time.perf_counter()
    src = work / "latex_src"
    if not unpack(eprint, src):
        return None
    sanitize(src)
    main = find_main(src)
    if main is None:
        return None
    md = _pandoc.convert(main, "latex", cwd=main.parent)
    return Extraction(
        extractor="latex-pandoc",
        version=f"pandoc {_pandoc.version()}",
        input_format="latex",
        input_file=str(main.relative_to(work)),
        markdown=md,
        references=bbl_references(src),
        seconds=time.perf_counter() - t0,
    )

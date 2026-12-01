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
    # LyX-style \global\long\def -> \def
    (re.compile(r"\\(?:global|long|protected)(?:\s*\\(?:global|long|protected))*\s*\\(def|edef|gdef)\b"), r"\\\1"),
]

# Figure-drawing environments: slow or unparseable for pandoc, and figures are not
# extracted anyway. Replaced with a visible placeholder so the omission is explicit.
DRAWING_ENVS = ("tikzpicture", "tikzcd", "axis", "groupplot", "pgfpicture")
PLACEHOLDER = r"\textit{[figure drawing omitted]}"


def _match_brace(s: str, i: int) -> int:
    """s[i] == '{'; return index just past the matching '}' (or len(s))."""
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == "\\":
            continue
        if c == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif c == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


def strip_drawings(text: str) -> str:
    for env in DRAWING_ENVS:
        text = re.sub(
            rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", lambda _m: PLACEHOLDER, text, flags=re.S
        )
    return text


def expand_column_types(text: str) -> str:
    """Remove \\newcolumntype definitions and rewrite their uses in tabular specs.

    Custom column X{arg} becomes p{arg}; argument-less custom columns become l.
    """
    names: dict[str, bool] = {}  # name -> takes an argument
    out, i = [], 0
    for m in re.finditer(r"\\newcolumntype\s*\{(.)\}\s*(\[(\d)\])?\s*(?=\{)", text):
        if m.start() < i:
            continue
        end = _match_brace(text, m.end())
        names[m.group(1)] = bool(m.group(3) and m.group(3) != "0")
        out.append(text[i:m.start()])
        i = end
    if not names:
        return text
    text = "".join(out) + text[i:]

    def fix_spec(spec: str) -> str:
        res, k = [], 0
        while k < len(spec):
            c = spec[k]
            if c in names:
                if names[c] and k + 1 < len(spec) and spec[k + 1] == "{":
                    e = _match_brace(spec, k + 1)
                    res.append("p" + spec[k + 1:e])
                    k = e
                    continue
                res.append("l")
            elif c == "{":  # skip over other columns' arguments, e.g. p{3cm} or >{...}
                e = _match_brace(spec, k)
                res.append(spec[k:e])
                k = e
                continue
            else:
                res.append(c)
            k += 1
        return "".join(res)

    pieces, k = [], 0
    for m in re.finditer(r"\\begin\{(tabular\*?|tabularx|tabulary|longtable|array)\}", text):
        if m.start() < k:
            continue
        j = m.end()
        # tabular*/tabularx/tabulary take a width argument before the column spec
        if m.group(1) in ("tabular*", "tabularx", "tabulary"):
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] == "{":
                j = _match_brace(text, j)
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "[":  # optional position argument
            j = text.find("]", j) + 1
        while j < len(text) and text[j].isspace():
            j += 1
        if j >= len(text) or text[j] != "{":
            continue
        e = _match_brace(text, j)
        pieces += [text[k:j], "{" + fix_spec(text[j + 1:e - 1]) + "}"]
        k = e
    return "".join(pieces) + text[k:]


def inline_code_to_texttt(text: str) -> str:
    """\\lstinline[opts]{code} / \\lstinline|code| -> \\texttt{code}.

    pandoc can hang on \\lstinline inside math (seen with mathescape in macros);
    \\texttt keeps the code text without the listings machinery.
    """
    text = re.sub(r"\\lstinline\s*(\[[^\]]*\])?\s*\{", r"\\texttt{", text)
    return re.sub(r"\\lstinline\s*(\[[^\]]*\])?\s*([^\s\w{\[])(.*?)\2", r"\\texttt{\3}", text)


def sanitize_text(text: str) -> str:
    for pat, rep in SANITIZE:
        text = pat.sub(rep, text)
    return inline_code_to_texttt(strip_drawings(expand_column_types(text)))


def sanitize(src: Path) -> None:
    for p in src.rglob("*.tex"):
        text = p.read_text(errors="ignore")
        new = sanitize_text(text)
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


BIB_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")
BIB_FIELD = re.compile(r"(\w+)\s*=\s*")
CITE_KEY = re.compile(r"@([\w:./+-]+)")


def _bib_fields(body: str) -> dict[str, str]:
    fields, i = {}, 0
    while (m := BIB_FIELD.search(body, i)):
        j = m.end()
        if j < len(body) and body[j] == "{":
            e = _match_brace(body, j)
            val = body[j + 1:e - 1]
        elif j < len(body) and body[j] == '"':
            e = body.find('"', j + 1) + 1 or len(body)
            val = body[j + 1:e - 1]
        else:
            e = j
            while e < len(body) and body[e] not in ",}":
                e += 1
            val = body[j:e]
        fields[m.group(1).lower()] = _strip_tex(val)
        i = max(e, m.end())
    return fields


def bib_references(src: Path, cited: set[str]) -> list[Reference]:
    """Parse .bib files, keeping only entries cited in the text (bibs are often shared/oversized)."""
    refs: list[Reference] = []
    for bib in sorted(src.rglob("*.bib")):
        text = bib.read_text(errors="ignore")
        for m in BIB_ENTRY.finditer(text):
            if m.group(1).lower() in ("string", "preamble", "comment") or m.group(2) not in cited:
                continue
            open_brace = text.index("{", m.start())
            f = _bib_fields(text[m.end():_match_brace(text, open_brace) - 1])
            authors = [a.strip() for a in f.get("author", "").split(" and ") if a.strip()]
            raw = ". ".join(x for x in (f.get("author"), f.get("title"), f.get("journal") or f.get("booktitle"), f.get("year")) if x)
            arx = f.get("eprint") if "arxiv" in (f.get("archiveprefix", "") + f.get("eprinttype", "")).lower() else None
            if not arx and (am := re.search(r"(\d{4}\.\d{4,5})", f.get("journal", "") + " " + f.get("url", ""))):
                arx = am.group(1)
            refs.append(Reference(raw=raw or m.group(2), title=f.get("title"), authors=authors,
                                  year=f.get("year"), doi=f.get("doi"), arxiv_id=arx))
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
    # standalone renders \\title and the abstract; shifting makes \\section level 2 under the title.
    md = _pandoc.convert(main, "latex", cwd=main.parent, standalone=True, shift_headings=1)
    return Extraction(
        extractor="latex-pandoc",
        version=f"pandoc {_pandoc.version()}",
        input_format="latex",
        input_file=str(main.relative_to(work)),
        markdown=md,
        references=bbl_references(src) or bib_references(src, set(CITE_KEY.findall(md))),
        seconds=time.perf_counter() - t0,
    )

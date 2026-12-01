"""Run extract+normalize for entries, pick a primary text, and write reports."""

from __future__ import annotations

import csv
import json
import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .extract import PRIORITY, registry
from .fetch import sha256
from .manifest import Entry
from .normalize import build
from .paths import PROCESSED, REPORTS, interim_dir, raw_dir
from .schema import Document


@dataclass
class Outcome:
    id: str
    docs: dict[str, Document] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    primary: str | None = None


def extract_entry(e: Entry, only: list[str] | None = None) -> Outcome:
    raw, work = raw_dir(e.id), interim_dir(e.id)
    out_dir = PROCESSED / e.id
    out_dir.mkdir(parents=True, exist_ok=True)
    res = Outcome(e.id)
    for name, fn in registry().items():
        if only and name not in only:
            continue
        try:
            x = fn(raw, work)
        except Exception as exc:  # noqa: BLE001
            res.errors[name] = f"{type(exc).__name__}: {exc}"
            (out_dir / f"{name}.error.txt").write_text(traceback.format_exc())
            continue
        (out_dir / f"{name}.error.txt").unlink(missing_ok=True)  # clear stale failures
        if x is None:
            continue
        doc = build(e, x, sha256(raw / x.input_file) if (raw / x.input_file).exists() else "")
        res.docs[name], res.seconds[name] = doc, x.seconds
        (out_dir / f"{name}.json").write_text(doc.model_dump_json(indent=2))
        (out_dir / f"{name}.md").write_text(doc.markdown)

    # Primary = highest-priority extractor whose output is not flagged short/garbled.
    # Consider outputs from earlier runs too, so `--only` re-runs can't downgrade it.
    available = dict(res.docs)
    for n in PRIORITY:
        f = out_dir / f"{n}.json"
        if n not in available and n not in res.errors and f.exists():
            available[n] = Document.model_validate_json(f.read_text())
    ranked = [n for n in PRIORITY if n in available]
    good = [n for n in ranked if not {"short", "garbled"} & set(available[n].quality.flags)]
    res.primary = (good or ranked or [None])[0]
    if res.primary:
        shutil.copyfile(out_dir / f"{res.primary}.json", PROCESSED / f"{e.id}.json")
        shutil.copyfile(out_dir / f"{res.primary}.md", PROCESSED / f"{e.id}.md")
    return res


def write_status(rows: list[dict], path: Path | None = None) -> Path:
    path = path or (REPORTS / "status.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict] = {}
    if path.exists():
        with path.open() as f:
            existing = {r["id"]: r for r in csv.DictReader(f)}
    for r in rows:
        existing[r["id"]] = {**existing.get(r["id"], {}), **r}
    fields = ["id", "fetched", "fetch_errors", "extractors", "primary", "flags", "words", "extract_errors"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(existing.values(), key=lambda r: r["id"]):
            w.writerow(r)
    return path


def compare_report(outcomes: list[Outcome]) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    lines = ["# Extractor comparison", "",
             "| doc | extractor | words | sections | math spans | refs | garbled | flags | sec |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for o in outcomes:
        for n, d in o.docs.items():
            q = d.quality
            star = " ★" if n == o.primary else ""
            lines.append(f"| {o.id} | {n}{star} | {q.words} | {q.sections} | {q.math_spans} | {len(d.references)} "
                         f"| {q.garbled_ratio:.4f} | {', '.join(q.flags)} | {o.seconds[n]:.1f} |")
        for n, err in o.errors.items():
            lines.append(f"| {o.id} | {n} | error: {err[:80]} | | | | | | |")
    lines += ["", "★ = chosen as primary text. Inspect `data/processed/<id>/<extractor>.md` side by side for math fidelity."]
    path = REPORTS / "compare.md"
    path.write_text("\n".join(lines) + "\n")
    (REPORTS / "compare.json").write_text(json.dumps(
        [{"id": o.id, "primary": o.primary, "errors": o.errors,
          "results": {n: {**d.quality.model_dump(), "refs": len(d.references), "seconds": o.seconds[n]}
                      for n, d in o.docs.items()}} for o in outcomes], indent=2))
    return path

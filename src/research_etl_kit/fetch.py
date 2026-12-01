"""Stage 1: download raw sources into data/raw/<id>/.

For arXiv papers we fetch every representation (LaTeX source, arXiv HTML, PDF)
so that extractors can be compared later without re-downloading.
Re-running is idempotent: files already present are skipped unless force=True.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .manifest import Entry
from .paths import raw_dir

USER_AGENT = "research-etl-kit/0.1 (academic research toolkit; polite crawler)"
# arXiv asks automated clients for <= 1 request every 3 seconds.
MIN_INTERVAL = {"arxiv.org": 3.0, "export.arxiv.org": 3.0}
DEFAULT_INTERVAL = 1.0
_last_hit: dict[str, float] = {}


@dataclass
class Target:
    name: str  # filename in raw dir
    url: str
    optional: bool = False  # e.g. arXiv HTML does not exist for every paper


@dataclass
class FetchResult:
    id: str
    files: dict[str, dict] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def targets_for(e: Entry) -> list[Target]:
    if e.source_type == "arxiv":
        a = e.source_id
        return [
            Target("eprint.bin", f"https://arxiv.org/e-print/{a}", optional=True),
            Target("arxiv.html", f"https://arxiv.org/html/{a}", optional=True),
            Target("paper.pdf", f"https://arxiv.org/pdf/{a}"),
        ]
    if e.source_type == "pdf":
        return [Target("paper.pdf", e.fetch_url)]
    if e.source_type == "doi":
        return [
            Target("page.html", e.url, optional=True),
            Target("paper.pdf", e.fetch_url, optional=True),
        ]
    if e.source_type == "github":
        return [Target("README.md", e.fetch_url)]
    # web, repository: landing page only; repository records may need a manual download.
    return [Target("page.html", e.fetch_url or e.url)]


def _throttle(url: str) -> None:
    host = urlparse(url).hostname or ""
    gap = MIN_INTERVAL.get(host, DEFAULT_INTERVAL)
    wait = _last_hit.get(host, 0) + gap - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_hit[host] = time.monotonic()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_entry(e: Entry, client: httpx.Client, force: bool = False) -> FetchResult:
    out = raw_dir(e.id)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "fetch.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {"id": e.id, "files": {}, "errors": {}}
    res = FetchResult(e.id)

    for t in targets_for(e):
        dest = out / t.name
        if dest.exists() and not force:
            res.files[t.name] = log["files"].get(t.name, {"url": t.url})
            continue
        _throttle(t.url)
        try:
            r = client.get(t.url)
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
            if t.name == "paper.pdf" and not r.content.startswith(b"%PDF"):
                raise ValueError(f"not a PDF (content-type {ctype})")
            dest.write_bytes(r.content)
            res.files[t.name] = {
                "url": str(r.url),
                "content_type": ctype,
                "bytes": len(r.content),
                "sha256": sha256(dest),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        except Exception as exc:  # noqa: BLE001 - record and continue
            msg = f"{type(exc).__name__}: {exc}"
            if t.optional:
                log.setdefault("missing_optional", {})[t.name] = msg
            else:
                res.errors[t.name] = msg

    if not res.files and not res.errors:
        res.errors["*"] = "no representation could be fetched: " + json.dumps(log.get("missing_optional", {}))
    log["files"].update(res.files)
    log["errors"] = res.errors
    log_path.write_text(json.dumps(log, indent=2))
    return res


def client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=httpx.Timeout(60.0),
    )

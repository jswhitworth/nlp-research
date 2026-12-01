"""Find text-friendly alternates (arXiv versions) for non-arXiv entries.

Queries the arXiv API and Semantic Scholar by title and reports matches with a
fuzzy-title score. Matches are *suggestions*: confirm them, then update the
manifest row (source_type=arxiv, source_id=<id>) yourself.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import httpx
from rapidfuzz import fuzz

from .manifest import Entry

ATOM = "{http://www.w3.org/2005/Atom}"


@dataclass
class Candidate:
    source: str
    title: str
    arxiv_id: str | None
    score: float
    url: str


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _score(a: str, b: str) -> float:
    return fuzz.token_set_ratio(_norm(a), _norm(b))


def search_arxiv(title: str, client: httpx.Client) -> list[Candidate]:
    words = " AND ".join(f"ti:{w}" for w in _norm(title).split()[:12])
    r = client.get("https://export.arxiv.org/api/query", params={"search_query": words, "max_results": 5})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for entry in root.findall(f"{ATOM}entry"):
        t = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        link = entry.findtext(f"{ATOM}id") or ""
        aid = re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[-1]) if "/abs/" in link else None
        out.append(Candidate("arxiv", t, aid, _score(title, t), link))
    return out


def search_semantic_scholar(title: str, client: httpx.Client) -> list[Candidate]:
    # Unauthenticated Semantic Scholar access is heavily rate-limited; back off on 429.
    for delay in (0, 5, 15, 30):
        time.sleep(delay)
        r = client.get(
            "https://api.semanticscholar.org/graph/v1/paper/search/match",
            params={"query": title, "fields": "title,externalIds,url"},
        )
        if r.status_code != 429:
            break
    if r.status_code == 404:
        return []
    r.raise_for_status()
    out = []
    for p in r.json().get("data", []):
        ext = p.get("externalIds") or {}
        out.append(Candidate("semantic_scholar", p.get("title", ""), ext.get("ArXiv"), _score(title, p.get("title", "")), p.get("url", "")))
    return out


def resolve(e: Entry, client: httpx.Client) -> list[Candidate]:
    cands: list[Candidate] = []
    for fn in (search_arxiv, search_semantic_scholar):
        try:
            cands += fn(e.title, client)
        except Exception as exc:  # noqa: BLE001
            cands.append(Candidate(fn.__name__, f"error: {exc}", None, 0.0, ""))
        time.sleep(3)
    return sorted(cands, key=lambda c: c.score, reverse=True)

"""Filesystem layout. Everything under DATA_DIR is git-ignored."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "resources" / "manifest.csv"
DATA_DIR = Path(os.environ.get("RESEARCH_ETL_KIT_DATA", REPO_ROOT / "data"))
RAW = DATA_DIR / "raw"
INTERIM = DATA_DIR / "interim"
PROCESSED = DATA_DIR / "processed"
REPORTS = DATA_DIR / "reports"


def raw_dir(doc_id: str) -> Path:
    return RAW / doc_id


def interim_dir(doc_id: str) -> Path:
    return INTERIM / doc_id

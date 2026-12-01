"""Filesystem layout. Everything under DATA_DIR is git-ignored (the repo ignores data/)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """`$ONTOKIT_DATA` if set, else `<repo>/data/ontokit`. Read at call time so tests and
    callers can redirect it."""
    return Path(os.environ.get("ONTOKIT_DATA") or REPO_ROOT / "data" / "ontokit")


def graphs_dir() -> Path:
    return data_dir() / "graphs"


def wordnet_dir() -> Path:
    return data_dir() / "wordnet"


def activations_dir() -> Path:
    return data_dir() / "cache" / "activations"

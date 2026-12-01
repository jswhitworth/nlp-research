"""Building `Dataset` records with content hashes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .schema import Dataset, canonical_json, make_id, sha256_hex


def items_sha256(items: Sequence[Any]) -> str:
    """Hash of a dataset's items as canonical JSON. Order matters."""
    return sha256_hex(canonical_json(list(items)))


def dataset_from_items(name: str, items: Sequence[Any], *, source: str, **fields) -> Dataset:
    """A `Dataset` record for in-memory items (prompts, labelled pairs, ...). The id is
    derived from the name and the content hash, so the same data gives the same record."""
    digest = items_sha256(items)
    return Dataset(id=make_id("dataset", name, digest), name=name, sha256=digest,
                   n_items=len(items), source=source, **fields)

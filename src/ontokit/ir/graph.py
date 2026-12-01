"""ConceptGraph: the in-memory container for IR records and their vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .evidence import RungStatus, profile
from .schema import (SCHEMA_VERSION, Assertion, Concept, Dataset, Evidence, EvidenceLevel,
                     Grounding, Record, Relation, TransferMap, VectorRef, canonical_json,
                     sha256_hex)

#: table name -> record class, in dependency order
TABLES: dict[str, type[Record]] = {
    "concepts": Concept, "datasets": Dataset, "groundings": Grounding, "relations": Relation,
    "evidence": Evidence, "transfer_maps": TransferMap, "assertions": Assertion,
}


class GraphError(ValueError):
    """A graph is internally inconsistent; `problems` lists every issue found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s): " + "; ".join(problems[:5])
                         + (" ..." if len(problems) > 5 else ""))


def array_sha256(a: np.ndarray) -> str:
    """Hash of an array's dtype, shape and little-endian C-order bytes."""
    a = np.ascontiguousarray(a)
    le = a.astype(a.dtype.newbyteorder("<"), copy=False)
    header = canonical_json({"dtype": le.dtype.str, "shape": list(a.shape)})
    return sha256_hex(header.encode() + le.tobytes())


def vector_ref(a: np.ndarray) -> VectorRef:
    digest = array_sha256(a)
    return VectorRef(key=f"v_{digest[:16]}", shape=tuple(a.shape), dtype=str(a.dtype), sha256=digest)


def _vector_refs(obj) -> list[VectorRef]:
    """Every VectorRef reachable inside a record."""
    if isinstance(obj, VectorRef):
        return [obj]
    if isinstance(obj, Record):
        return [r for name in type(obj).model_fields for r in _vector_refs(getattr(obj, name))]
    if isinstance(obj, (list, tuple)):
        return [r for item in obj for r in _vector_refs(item)]
    if isinstance(obj, dict):
        return [r for item in obj.values() for r in _vector_refs(item)]
    return []


@dataclass
class ConceptGraph:
    name: str
    concepts: dict[str, Concept] = field(default_factory=dict)
    datasets: dict[str, Dataset] = field(default_factory=dict)
    groundings: dict[str, Grounding] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)
    evidence: dict[str, Evidence] = field(default_factory=dict)
    transfer_maps: dict[str, TransferMap] = field(default_factory=dict)
    assertions: dict[str, Assertion] = field(default_factory=dict)
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    # ------------------------------------------------------------------ building

    def table(self, name: str) -> dict[str, Record]:
        return getattr(self, name)

    def add(self, *records: Record) -> None:
        """Add records. Re-adding an identical record is a no-op; a different record
        under an existing id is an error (records are immutable; the evidence ledger in
        particular is append-only)."""
        for rec in records:
            name = next((t for t, cls in TABLES.items() if isinstance(rec, cls)), None)
            if name is None:
                raise TypeError(f"not an IR record: {type(rec).__name__}")
            existing = self.table(name).get(rec.id)
            if existing is not None and existing != rec:
                raise GraphError([f"{rec.id} already exists in {name} with different content"])
            self.table(name)[rec.id] = rec

    def add_vector(self, a: np.ndarray) -> VectorRef:
        """Store an array (content-addressed) and return its reference."""
        a = np.ascontiguousarray(a)
        ref = vector_ref(a)
        self.vectors.setdefault(ref.key, a)
        return ref

    def vector(self, ref: VectorRef) -> np.ndarray:
        a = self.vectors[ref.key]
        if tuple(a.shape) != ref.shape or str(a.dtype) != ref.dtype or array_sha256(a) != ref.sha256:
            raise GraphError([f"vector {ref.key} does not match its reference"])
        return a

    # ------------------------------------------------------------------- queries

    def find_by_alias(self, scheme: str, value: str) -> Concept | None:
        for c in self.concepts.values():
            if any(a.scheme == scheme and a.value == value for a in c.aliases):
                return c
        return None

    def resolve(self, key: str) -> Concept:
        """A concept by id or by `scheme:value` alias (e.g. `wn30:dog.n.01`)."""
        if key in self.concepts:
            return self.concepts[key]
        scheme, _, value = key.partition(":")
        found = self.find_by_alias(scheme, value) if value else None
        if found is None:
            raise KeyError(f"no concept {key!r} in graph {self.name!r}")
        return found

    def groundings_of(self, concept_id: str) -> list[Grounding]:
        return [g for g in self.groundings.values() if g.concept_id == concept_id]

    def parents(self, concept_id: str, kind: str = "is_a") -> list[str]:
        return sorted(r.target for r in self.relations.values()
                      if r.kind == kind and concept_id in r.sources)

    def children(self, concept_id: str, kind: str = "is_a") -> list[str]:
        return sorted(s for r in self.relations.values()
                      if r.kind == kind and r.target == concept_id for s in r.sources)

    def descendants(self, concept_id: str, kind: str = "is_a") -> set[str]:
        child_map: dict[str, list[str]] = {}
        for r in self.relations.values():
            if r.kind == kind:
                for s in r.sources:
                    child_map.setdefault(r.target, []).append(s)
        out: set[str] = set()
        stack = [concept_id]
        while stack:
            for child in child_map.get(stack.pop(), ()):
                if child not in out:
                    out.add(child)
                    stack.append(child)
        return out

    def evidence_for(self, subject_id: str, *, include_groundings: bool = True,
                     model_id: str | None = None) -> list[Evidence]:
        """Evidence about a record. For a concept this includes evidence about its
        groundings; `model_id` restricts to results whose scope names that model, since a
        result in one model says nothing about another (plan §1.2)."""
        ids = {subject_id}
        if include_groundings and subject_id in self.concepts:
            ids |= {g.id for g in self.groundings_of(subject_id)}
        out = [e for e in self.evidence.values() if ids & set(e.subjects)]
        if model_id is not None:
            out = [e for e in out if e.scope and any(m.id == model_id for m in e.scope.models)]
        return sorted(out, key=lambda e: e.id)

    def profile(self, subject_id: str, **kw) -> dict[EvidenceLevel, RungStatus]:
        """Per-rung evidence status for a record (see `ontokit.ir.evidence`)."""
        return profile(self.evidence_for(subject_id, **kw))

    def assertions_at(self, holder: str, valid_time, as_of: datetime | None = None) -> list[Assertion]:
        """What `holder` held at `valid_time`, as we knew it at record time `as_of`.

        The two axes are independent: `valid_time` selects by when the state held
        (datetime or turn index, matching the records), `as_of` hides anything recorded
        later, including later-recorded supersessions."""
        known = [a for a in self.assertions.values()
                 if a.holder == holder and (as_of is None or a.recorded_at <= as_of)]
        known_ids = {a.id for a in known}
        out = []
        for a in known:
            if isinstance(a.valid_from, int) != isinstance(valid_time, int):
                continue
            if a.valid_from > valid_time or (a.valid_to is not None and a.valid_to <= valid_time):
                continue
            if a.superseded_by in known_ids:
                continue
            out.append(a)
        return sorted(out, key=lambda a: a.id)

    # ---------------------------------------------------------------- validation

    def problems(self) -> list[str]:
        """Every dangling reference, vector mismatch and `is_a`/`part_of` cycle."""
        p: list[str] = []
        all_ids = {i for t in TABLES for i in self.table(t)}

        def need(owner: str, ref: str | None, table: str) -> None:
            if ref is not None and ref not in self.table(table):
                p.append(f"{owner}: {ref} not in {table}")

        for g in self.groundings.values():
            need(g.id, g.concept_id, "concepts")
            need(g.id, g.dataset_id, "datasets")
        for r in self.relations.values():
            for c in (*r.sources, r.target):
                need(r.id, c, "concepts")
            for gid in r.realized_by:
                need(r.id, gid, "groundings")
        for e in self.evidence.values():
            need(e.id, e.dataset_id, "datasets")
            p += [f"{e.id}: subject {s} not in graph" for s in e.subjects if s not in all_ids]
        for t in self.transfer_maps.values():
            need(t.id, t.fit_on, "datasets")
        for a in self.assertions.values():
            need(a.id, a.content.predicate, "concepts")
            need(a.id, a.superseded_by, "assertions")

        used: set[str] = set()
        for t in TABLES:
            for rec in self.table(t).values():
                for ref in _vector_refs(rec):
                    used.add(ref.key)
                    if ref.key not in self.vectors:
                        p.append(f"{rec.id}: vector {ref.key} missing")
                    else:
                        try:
                            self.vector(ref)
                        except GraphError as exc:
                            p += [f"{rec.id}: {m}" for m in exc.problems]
        p += [f"vector {k} is not referenced by any record" for k in sorted(set(self.vectors) - used)]

        for kind in ("is_a", "part_of"):
            edges: dict[str, list[str]] = {}
            for r in self.relations.values():
                if r.kind == kind:
                    edges.setdefault(r.sources[0], []).append(r.target)
            state: dict[str, int] = {}
            for start in edges:
                stack = [(start, iter(edges.get(start, ())))]
                state.setdefault(start, 1)
                while stack:
                    node, it = stack[-1]
                    nxt = next(it, None)
                    if nxt is None:
                        state[node] = 2
                        stack.pop()
                    elif state.get(nxt) == 1:
                        p.append(f"{kind} cycle through {nxt}")
                    elif nxt not in state:
                        state[nxt] = 1
                        stack.append((nxt, iter(edges.get(nxt, ()))))
        return p

    def validate(self) -> None:
        problems = self.problems()
        if problems:
            raise GraphError(problems)

    # -------------------------------------------------------------------- hashing

    def content_hash(self) -> str:
        """Hash of all records and vectors, independent of file encoding and of the
        graph's name and insertion order."""
        body = {t: {i: rec.model_dump(mode="json") for i, rec in sorted(self.table(t).items())}
                for t in TABLES}
        body["vectors"] = {k: array_sha256(v) for k, v in sorted(self.vectors.items())}
        body["schema_version"] = self.schema_version
        return sha256_hex(canonical_json(body))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConceptGraph):
            return NotImplemented
        return (self.name == other.name and self.schema_version == other.schema_version
                and all(self.table(t) == other.table(t) for t in TABLES)
                and self.vectors.keys() == other.vectors.keys()
                and all(v.dtype == other.vectors[k].dtype and np.array_equal(v, other.vectors[k])
                        for k, v in self.vectors.items()))

    def summary(self) -> dict[str, int]:
        return {**{t: len(self.table(t)) for t in TABLES}, "vectors": len(self.vectors)}

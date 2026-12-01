"""Plain-data operations shared by the CLI and the MCP server."""

from __future__ import annotations

from pathlib import Path

from .bench import registry
from .ir import store
from .ir.evidence import RULE_VERSION, assess
from .ir.graph import ConceptGraph
from .ir.io import wordnet
from .ir.schema import Concept


def _label(c: Concept) -> str | None:
    return c.labels[0].text if c.labels else None


def _aliases(c: Concept) -> list[str]:
    return [f"{a.scheme}:{a.value}" for a in c.aliases]


def _type_name(c: Concept) -> str:
    """`manifold(linear)` for a manifold, else the type's kind."""
    metric = getattr(c.type, "metric", None)
    return f"{c.type.kind}({metric})" if metric else c.type.kind


def _brief(g: ConceptGraph, cid: str) -> dict:
    c = g.concepts[cid]
    return {"id": cid, "label": _label(c), "aliases": _aliases(c)}


def _domain_relations(g: ConceptGraph, cid: str) -> list[dict]:
    """A concept's `has_attribute` and `references` relations, in both directions. For a
    relation taken from database catalogs, `declared` lists each catalog that declares it
    and whether that engine guarantees it; `enforced` is True if any does (False: only
    declared; None: no such record)."""
    prefix = "sql-catalog:"
    rows = []
    for r in g.relations.values():
        if r.kind not in ("has_attribute", "references"):
            continue
        ends = [("out", r.target)] if r.sources[0] == cid else []
        ends += [("in", r.sources[0])] if r.target == cid else []
        declared = sorted(
            ({"catalog": g.datasets[e.dataset_id].name.removeprefix(prefix), "enforced": bool(e.value)}
             for e in g.evidence_for(r.id) if e.metric == "enforced" and e.dataset_id in g.datasets),
            key=lambda d: (not d["enforced"], d["catalog"]))
        enforced = any(d["enforced"] for d in declared) if declared else None
        for direction, other in ends:
            rows.append({"id": r.id, "kind": r.kind, "direction": direction, "predicate": r.predicate,
                         "cardinality": r.cardinality, "optional": r.optional, "enforced": enforced,
                         "declared": declared,
                         "source": r.source, "other": {**_brief(g, other), "type": _type_name(g.concepts[other])}})
    return sorted(rows, key=lambda x: (x["kind"], x["direction"], x["other"]["aliases"], x["predicate"] or ""))


def list_graphs() -> list[dict]:
    return store.list_graphs()


def list_concepts(graph: str, *, limit: int = 50, query: str | None = None) -> dict:
    """Concepts of a stored graph, optionally filtered by a substring of a label or alias."""
    g = store.load(graph)
    q = query.lower() if query else None
    rows = []
    for cid, c in sorted(g.concepts.items(), key=lambda kv: (_aliases(kv[1]), kv[0])):
        texts = [label.text for label in c.labels] + _aliases(c)
        if q and not any(q in t.lower() for t in texts):
            continue
        rows.append({"id": cid, "label": _label(c), "aliases": _aliases(c), "type": c.type.kind,
                     "groundings": len(g.groundings_of(cid))})
    return {"graph": graph, "total": len(rows), "concepts": rows[:limit]}


def show_concept(graph: str, key: str) -> dict:
    """One concept (by id or `scheme:value` alias) with its neighbours, groundings,
    evidence and per-rung evidence profile."""
    g = store.load(graph)
    c = g.resolve(key)
    evidence = []
    for e in g.evidence_for(c.id):
        evidence.append({
            "id": e.id, "level": e.level.name, "status": assess(e), "test": e.test,
            "claim": e.claim, "metric": e.metric, "value": e.value, "ci": e.ci, "n": e.n,
            "baselines": {name: b.model_dump(exclude_none=True) for name, b in e.baselines.items()},
            "subjects": e.subjects, "refs": e.refs, "seed": e.seed, "dataset_id": e.dataset_id,
            "scope": e.scope.model_dump(mode="json") if e.scope else None,
        })
    return {
        "graph": graph,
        "id": c.id,
        "type": c.type.model_dump(),
        "labels": [label.model_dump() for label in c.labels],
        "definition": c.definition,
        "aliases": _aliases(c),
        "source": c.source,
        "parents": sorted((_brief(g, p) for p in g.parents(c.id)), key=lambda x: x["aliases"]),
        "children": sorted((_brief(g, ch) for ch in g.children(c.id)), key=lambda x: x["aliases"]),
        "relations": _domain_relations(g, c.id),
        "groundings": [{
            "id": gr.id, "model": gr.model.id, "revision": gr.model.revision,
            "locus": gr.locus.key(), "inner_product": gr.inner_product, "estimator": gr.estimator,
            "has_measure": gr.measure is not None, "has_intervene": gr.intervene is not None,
            "fidelity": gr.fidelity,
        } for gr in g.groundings_of(c.id)],
        "evidence": evidence,
        "evidence_profile": {f"L{int(lvl)}": status for lvl, status in g.profile(c.id).items()},
        "evidence_rule_version": RULE_VERSION,
    }


def import_wordnet(root: str, *, graph: str | None = None, max_depth: int | None = None,
                   fixture: Path | None = None) -> dict:
    """Import a WordNet subtree into a stored graph (created if absent; importing again
    is idempotent). Uses the pinned download unless a fixture file is given."""
    source = wordnet.FixtureWordNet(fixture) if fixture else wordnet.NltkWordNet()
    name = graph or "wn-" + root.replace(".", "-").replace("_", "-")
    existing = store.load(name) if any(m["name"] == name for m in store.list_graphs()) else None
    before = existing.summary() if existing else {"concepts": 0, "relations": 0}
    g = wordnet.import_subtree(source, root, max_depth=max_depth, graph=existing, graph_name=name)
    manifest = store.save(g)
    after = g.summary()
    return {"graph": name, "root": root, "root_id": wordnet.concept_id(root),
            "concepts": after["concepts"], "relations": after["relations"],
            "added_concepts": after["concepts"] - before["concepts"],
            "added_relations": after["relations"] - before["relations"],
            "graph_sha256": manifest["graph_sha256"], "path": str(store.graph_dir(name))}


def import_sql(snapshot_paths: Path | list[Path], *, graph: str | None = None, include_views: bool = False,
               shared_pk_is_a: bool = False, strip_prefixes: list[str] | None = None,
               schema_map: dict[str, str] | None = None) -> dict:
    """Build a stored graph from one or more database catalog snapshots
    (`ontokit sql snapshot`). Several snapshots of the same data are merged: tables that
    match by name become one concept. The graph is rebuilt each time, replacing any graph
    of that name: a catalog changes, and a concept's records must match the snapshots
    they came from."""
    from .ir.io.sql import SchemaSnapshot, import_snapshots

    paths = [snapshot_paths] if isinstance(snapshot_paths, (str, Path)) else list(snapshot_paths)
    g, report = import_snapshots([SchemaSnapshot.load(p) for p in paths], graph_name=graph,
                                 include_views=include_views, shared_pk_is_a=shared_pk_is_a,
                                 strip_prefixes=strip_prefixes or (), schema_map=schema_map)
    manifest = store.save(g)
    return {"graph": g.name, **report, "graph_sha256": manifest["graph_sha256"],
            "path": str(store.graph_dir(g.name))}


def list_bench_targets(*, phase: str | None = None, module: str | None = None) -> list[dict]:
    from .bench.runner import IMPLEMENTATIONS

    return [{
        "id": t.id, "module": t.module, "phase": t.phase, "tier": t.tier, "dataset": t.dataset,
        "model": t.model, "refs": t.refs, "unreviewed_source": t.unreviewed_source, "note": t.note,
        "implemented": t.id in IMPLEMENTATIONS,
        "metrics": [{"name": m.name, "expected": m.expected()} for m in t.metrics],
    } for t in registry.select(phase=phase, module=module)]

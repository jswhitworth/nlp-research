"""On-disk store for concept graphs: Parquet records (written through DuckDB) plus
safetensors vectors, with content hashes (plan §10 decision 5).

Layout, under `data/ontokit/graphs/<name>/`:

    manifest.json           schema/rule versions, graph hash, per-file sha256 and row counts
    <table>.parquet         one per record table; queryable columns plus the full record
                            as canonical JSON in `json`
    vectors.safetensors     every array, keyed by its content-addressed `v_<hex>` key

`graph_sha256` is computed from canonical record JSON and array hashes, so it identifies
content independently of how Parquet happens to encode it. `load` checks every file hash,
the graph hash and all internal references.

The typed columns exist so sweeps can be queried without parsing JSON, e.g. all
groundings at one layer (`connect(name)` then SQL over the `groundings` view).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import duckdb
import numpy as np
from safetensors.numpy import load_file, save_file

from ..paths import graphs_dir
from .evidence import RULE_VERSION, assess
from .graph import TABLES, ConceptGraph, GraphError
from .schema import SCHEMA_VERSION, Record

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
MANIFEST = "manifest.json"
VECTORS = "vectors.safetensors"


class StoreError(RuntimeError):
    pass


def _layer_bounds(layer) -> tuple[int | None, int | None]:
    if layer is None:
        return None, None
    return (layer[0], layer[1]) if isinstance(layer, tuple) else (layer, layer)


def _model_id(side) -> str | None:
    return None if isinstance(side, str) else side.model.id


#: table -> (column name, DuckDB type, getter). `id` and `json` are added to every table.
COLUMNS: dict[str, list[tuple[str, str, object]]] = {
    "concepts": [
        ("kind", "VARCHAR", lambda c: c.type.kind),
        ("label", "VARCHAR", lambda c: c.labels[0].text if c.labels else None),
        ("source", "VARCHAR", lambda c: c.source),
        ("aliases", "VARCHAR[]", lambda c: [f"{a.scheme}:{a.value}" for a in c.aliases]),
    ],
    "datasets": [
        ("name", "VARCHAR", lambda d: d.name),
        ("sha256", "VARCHAR", lambda d: d.sha256),
        ("n_items", "BIGINT", lambda d: d.n_items),
        ("llm_generated", "BOOLEAN", lambda d: d.llm_generated),
    ],
    "groundings": [
        ("concept_id", "VARCHAR", lambda g: g.concept_id),
        ("model_id", "VARCHAR", lambda g: g.model.id),
        ("revision", "VARCHAR", lambda g: g.model.revision),
        ("site", "VARCHAR", lambda g: g.locus.site),
        ("layer_lo", "INTEGER", lambda g: _layer_bounds(g.locus.layer)[0]),
        ("layer_hi", "INTEGER", lambda g: _layer_bounds(g.locus.layer)[1]),
        ("head", "INTEGER", lambda g: g.locus.head),
        ("token_position", "VARCHAR", lambda g: str(g.locus.token_position)),
        ("basis", "VARCHAR", lambda g: g.locus.basis),
        ("inner_product", "VARCHAR", lambda g: g.inner_product),
        ("estimator", "VARCHAR", lambda g: g.estimator),
    ],
    "relations": [
        ("kind", "VARCHAR", lambda r: r.kind),
        ("sources", "VARCHAR[]", lambda r: list(r.sources)),
        ("target", "VARCHAR", lambda r: r.target),
        ("predicate", "VARCHAR", lambda r: r.predicate),
        ("cardinality", "VARCHAR", lambda r: r.cardinality),
        ("source", "VARCHAR", lambda r: r.source),
    ],
    "evidence": [
        ("subjects", "VARCHAR[]", lambda e: list(e.subjects)),
        ("level", "INTEGER", lambda e: int(e.level)),
        ("test", "VARCHAR", lambda e: e.test),
        ("metric", "VARCHAR", lambda e: e.metric),
        ("value", "DOUBLE", lambda e: e.value),
        # Derived at save time; recompute with `assess` if RULE_VERSION has moved on.
        ("status", "VARCHAR", lambda e: assess(e)),
        ("rule_version", "VARCHAR", lambda e: RULE_VERSION),
        ("dataset_id", "VARCHAR", lambda e: e.dataset_id),
    ],
    "transfer_maps": [
        ("kind", "VARCHAR", lambda t: t.kind),
        ("source_model", "VARCHAR", lambda t: t.source.model.id),
        ("target_model", "VARCHAR", lambda t: _model_id(t.target)),
    ],
    "assertions": [
        ("holder", "VARCHAR", lambda a: a.holder),
        ("modality", "VARCHAR", lambda a: a.modality),
        ("recorded_at", "VARCHAR", lambda a: a.recorded_at.isoformat()),
    ],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sql_path(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def graph_dir(name: str, root: Path | None = None) -> Path:
    if not _NAME_RE.match(name):
        raise StoreError(f"graph name {name!r} must match {_NAME_RE.pattern}")
    return (root or graphs_dir()) / name


def _write_table(con: duckdb.DuckDBPyConnection, table: str, records: list[Record], path: Path) -> None:
    cols = COLUMNS[table]
    ddl = ", ".join(["id VARCHAR", *[f'"{n}" {t}' for n, t, _ in cols], "json VARCHAR"])
    con.execute(f'CREATE TABLE "{table}" ({ddl})')
    if records:
        marks = ", ".join("?" * (len(cols) + 2))
        con.executemany(
            f'INSERT INTO "{table}" VALUES ({marks})',
            [[r.id, *[get(r) for _, _, get in cols], r.content_json()] for r in records],
        )
    con.execute(f'COPY (SELECT * FROM "{table}" ORDER BY id) TO {_sql_path(path)} (FORMAT PARQUET)')


def save(graph: ConceptGraph, root: Path | None = None) -> dict:
    """Validate and write a graph, replacing any stored graph of the same name.
    Returns the manifest."""
    graph.validate()
    target = graph_dir(graph.name, root)
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        files: dict[str, dict] = {}
        con = duckdb.connect(":memory:")
        try:
            for table in TABLES:
                records = [rec for _, rec in sorted(graph.table(table).items())]
                path = tmp / f"{table}.parquet"
                _write_table(con, table, records, path)
                files[path.name] = {"sha256": _sha256_file(path), "rows": len(records)}
        finally:
            con.close()
        save_file({k: np.ascontiguousarray(v) for k, v in sorted(graph.vectors.items())}, str(tmp / VECTORS))
        files[VECTORS] = {"sha256": _sha256_file(tmp / VECTORS), "rows": len(graph.vectors)}
        manifest = {
            "name": graph.name,
            "schema_version": graph.schema_version,
            "rule_version": RULE_VERSION,
            "graph_sha256": graph.content_hash(),
            "files": files,
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if target.exists():
            old = target.with_name(f".{target.name}.old-{os.getpid()}")
            target.rename(old)
            tmp.rename(target)
            shutil.rmtree(old)
        else:
            tmp.rename(target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return manifest


def read_manifest(name: str, root: Path | None = None) -> dict:
    path = graph_dir(name, root) / MANIFEST
    if not path.exists():
        raise StoreError(f"no stored graph {name!r} at {path.parent}")
    return json.loads(path.read_text())


def load(name: str, root: Path | None = None, *, verify: bool = True) -> ConceptGraph:
    """Read a stored graph. With `verify` (default) every file hash, the graph hash and
    all internal references are checked; a mismatch raises `StoreError`."""
    directory = graph_dir(name, root)
    manifest = read_manifest(name, root)
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise StoreError(f"graph {name!r} has schema {manifest['schema_version']}, "
                         f"this ontokit reads {SCHEMA_VERSION} (no migrations exist yet)")
    if verify:
        for fname, info in manifest["files"].items():
            actual = _sha256_file(directory / fname)
            if actual != info["sha256"]:
                raise StoreError(f"{name}/{fname}: sha256 mismatch (file changed since it was saved)")
    graph = ConceptGraph(name=manifest["name"], schema_version=manifest["schema_version"])
    con = duckdb.connect(":memory:")
    try:
        for table, cls in TABLES.items():
            rows = con.execute(
                f"SELECT json FROM read_parquet({_sql_path(directory / f'{table}.parquet')}) ORDER BY id"
            ).fetchall()
            for (raw,) in rows:
                rec = cls.model_validate_json(raw)
                graph.table(table)[rec.id] = rec
    finally:
        con.close()
    graph.vectors = dict(load_file(str(directory / VECTORS)))
    if verify:
        try:
            graph.validate()
        except GraphError as exc:
            raise StoreError(f"stored graph {name!r} is inconsistent: {exc}") from exc
        if graph.content_hash() != manifest["graph_sha256"]:
            raise StoreError(f"stored graph {name!r}: content hash does not match its manifest")
    return graph


def list_graphs(root: Path | None = None) -> list[dict]:
    base = root or graphs_dir()
    out = []
    for path in sorted(base.glob(f"*/{MANIFEST}")) if base.exists() else []:
        m = json.loads(path.read_text())
        out.append({"name": m["name"], "graph_sha256": m["graph_sha256"],
                    "schema_version": m["schema_version"],
                    **{f.removesuffix(".parquet").removesuffix(".safetensors"): i["rows"]
                       for f, i in m["files"].items()}})
    return out


def connect(name: str, root: Path | None = None) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection with one view per record table of a stored graph,
    for ad-hoc SQL over the typed columns."""
    directory = graph_dir(name, root)
    read_manifest(name, root)
    con = duckdb.connect(":memory:")
    for table in TABLES:
        con.execute(f'CREATE VIEW "{table}" AS SELECT * FROM '
                    f"read_parquet({_sql_path(directory / f'{table}.parquet')})")
    return con

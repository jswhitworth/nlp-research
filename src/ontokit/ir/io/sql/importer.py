"""Turn a `SchemaSnapshot` into a concept graph: what a database *declares*, and no more.

Rules (all deterministic; ids derive from names, so a re-import gives the same graph):

| Catalog | Graph |
|---|---|
| table | entity concept (`hierarchy_node`), alias `<engine>:<database>.<schema>.<table>` |
| column outside every imported foreign key | attribute concept plus a `has_attribute` relation |
| foreign key | `references` relation from the referencing table to the referenced one, `predicate` = its columns |
| pure join table (two foreign keys that cover all its columns, referenced by nothing) | one many-to-many `references` relation, `predicate` = the table name; no concept |
| Postgres `INHERITS` | `is_a` |

The table-to-class, column-to-property, foreign-key-to-reference core is the W3C Direct
Mapping of Relational Data to RDF (https://www.w3.org/TR/rdb-direct-mapping/, a W3C
Recommendation of 27 September 2012). It is not in the research corpus, and the rest of
this module is our design (*speculative*).

**A shared primary key is not treated as subtyping.** When a table's primary key is also
a foreign key, the catalog declares a mandatory one-to-one reference. That is how
table-per-subclass inheritance is stored, but it is equally how an extension table is
stored (`user_settings` is not a kind of `user`), and the catalog cannot tell them apart.
Such pairs are listed in the report as `subtype_candidates`; `shared_pk_is_a=True` also
adds an `is_a` relation for each, marked with its own source.

**Declared is not the same as true.** Every `references` and `is_a` relation gets an L0
evidence record with metric `enforced`: 1 if the engine guarantees the constraint for
every row, 0 if it is only declared (all keys on standard Snowflake tables). L0 means
proposed: nothing here tests a relation against the data.

**Column types become geometry hypotheses** for later phases to test in models, since a
concept's type is a hypothesis, not an assumption (plan §2 principle 2):

- boolean: a direction (lrh-geometry#7);
- declared enum: a polytope (geometry-of-concepts-dissertation#34);
- number, date, timestamp, interval: a one-dimensional manifold with a linear metric;
  time of day: a circular one (metric names from shape-happens#11);
- everything else, and any number that is a key on its own (an identifier, not a
  magnitude): untyped.

The metrics are defaults, not findings. In models, dates were found to be circular and
durations log-linear (shape-happens#17), so the metric should be swept, not trusted.
"""

from __future__ import annotations

import re

from ...graph import ConceptGraph
from ...schema import (Concept, ConceptType, Dataset, DirectionType, Evidence, EvidenceLevel,
                       ExternalId, HierarchyNodeType, Label, ManifoldType, PolytopeType, Relation,
                       UntypedType, make_id)
from .snapshot import Column, ForeignKey, SchemaSnapshot, Table

SOURCE = "sql-catalog"
SHARED_PK_SOURCE = "shared-primary-key"

Ref = tuple[str, str]


def default_graph_name(snapshot: SchemaSnapshot) -> str:
    slug = re.sub(r"[^a-z0-9_.-]+", "-", snapshot.database.lower()).strip("-") or "db"
    return f"sql-{snapshot.engine}-{slug}"


def table_concept_id(snapshot: SchemaSnapshot, schema: str, table: str) -> str:
    return make_id("concept", SOURCE, snapshot.engine, snapshot.database, schema, table)


def column_concept_id(snapshot: SchemaSnapshot, schema: str, table: str, column: str) -> str:
    return make_id("concept", SOURCE, snapshot.engine, snapshot.database, schema, table, column)


def _words(name: str) -> str:
    """`ORDER_ITEMS` -> `order items`. The exact name is kept in the alias."""
    text = re.sub(r"\s+", " ", name.replace("_", " ")).strip()
    return (text.lower() if text.isupper() else text) or name


def attribute_type(column: Column, *, identifier: bool) -> ConceptType:
    """The geometry hypothesis for a column (see the module docstring)."""
    kind = column.type_class
    if kind == "boolean":
        return DirectionType()
    if kind == "enum":
        return PolytopeType()
    if kind == "time":
        return ManifoldType(metric="circular", intrinsic_dim=1)
    if kind in ("date", "timestamp", "interval") or (kind == "number" and not identifier):
        return ManifoldType(metric="linear", intrinsic_dim=1)
    return UntypedType()


def _is_junction(table: Table, resolved: list[tuple[ForeignKey, Ref]], referenced: set[Ref]) -> bool:
    """A pure join table: exactly two foreign keys, both imported, which between them
    cover every column and share none, on a table nothing else refers to. A join table
    with a payload column (a quantity, a date) stays an entity."""
    if table.kind != "table" or table.inherits or table.ref in referenced:
        return False
    if len(table.foreign_keys) != 2 or len(resolved) != 2:
        return False
    a, b = (set(fk.columns) for fk, _ in resolved)
    return bool(a) and bool(b) and not (a & b) and (a | b) == {c.name for c in table.columns}


def import_snapshot(snapshot: SchemaSnapshot, *, graph_name: str | None = None,
                    include_views: bool = False, shared_pk_is_a: bool = False,
                    ) -> tuple[ConceptGraph, dict]:
    """Build a new graph from a snapshot. Returns the graph and a report of what the
    rules did, including what they could not use."""
    engine, database = snapshot.engine, snapshot.database
    source = f"{SOURCE}:{engine}"
    digest = snapshot.sha256()
    graph = ConceptGraph(name=graph_name or default_graph_name(snapshot))
    dataset = Dataset(id=make_id("dataset", SOURCE, digest), name=f"{SOURCE}:{engine}:{database}",
                      sha256=digest, n_items=len(snapshot.tables),
                      source=f"{engine} catalog of {database}, read by {snapshot.extractor}")
    graph.add(dataset)

    tables = {t.ref: t for t in snapshot.tables if t.kind == "table" or include_views}
    qualified = lambda ref: f"{ref[0]}.{ref[1]}"  # noqa: E731

    # Foreign keys whose target is in the graph; the rest cannot become relations.
    resolved: dict[Ref, list[tuple[ForeignKey, Ref]]] = {}
    dangling: list[str] = []
    for ref, t in tables.items():
        resolved[ref] = []
        for fk in t.foreign_keys:
            target = (fk.ref_schema, fk.ref_table)
            if fk.ref_database is None and target in tables:
                resolved[ref].append((fk, target))
            else:
                where = f"{fk.ref_database}." if fk.ref_database else ""
                dangling.append(f"{qualified(ref)}({','.join(fk.columns) or fk.name}) -> "
                                f"{where}{qualified(target)}")
    referenced = {target for fks in resolved.values() for _, target in fks}
    junctions = {ref for ref, t in tables.items() if _is_junction(t, resolved[ref], referenced)}
    entities = {ref: t for ref, t in tables.items() if ref not in junctions}

    def cid(ref: Ref) -> str:
        return table_concept_id(snapshot, *ref)

    def declare(relation: Relation, *, test: str, claim: str, enforced: bool, rely: bool | None) -> None:
        graph.add(relation, Evidence(
            id=make_id("evidence", SOURCE, digest, relation.id, test), subjects=[relation.id],
            claim=claim, test=test, level=EvidenceLevel.L0_PROPOSED, metric="enforced",
            value=1.0 if enforced else 0.0, secondary={} if rely is None else {"rely": float(rely)},
            dataset_id=dataset.id, recorded_at=snapshot.captured_at))

    # ---- entities and their attributes
    n_attributes = 0
    for ref, t in sorted(entities.items()):
        graph.add(Concept(
            id=cid(ref), type=HierarchyNodeType(), definition=t.comment,
            labels=[Label(text=_words(t.name), source=source)],
            aliases=[ExternalId(scheme=engine, value=f"{database}.{qualified(ref)}")], source=source))
        in_fk = {c for fk, _ in resolved[ref] for c in fk.columns}
        single_keys = {k.columns[0] for k in ([t.primary_key] if t.primary_key else []) + t.unique_keys
                       if len(k.columns) == 1}
        parents_imported = any((p.schema_name, p.name) in entities for p in t.inherits)
        for col in t.columns:
            if col.name in in_fk or (col.inherited and parents_imported):
                continue  # expressed by a `references` relation, or by the parent's attribute
            col_id = column_concept_id(snapshot, *ref, col.name)
            graph.add(
                Concept(id=col_id, type=attribute_type(col, identifier=col.name in single_keys),
                        definition=col.comment, labels=[Label(text=_words(col.name), source=source)],
                        aliases=[ExternalId(scheme=engine, value=f"{database}.{qualified(ref)}.{col.name}")],
                        source=source),
                Relation(id=make_id("relation", SOURCE, engine, database, "has_attribute", *ref, col.name),
                         kind="has_attribute", sources=[cid(ref)], target=col_id,
                         cardinality="one_to_one" if col.name in single_keys else "many_to_one",
                         optional=col.nullable, source=source))
            n_attributes += 1

    # ---- declared inheritance
    is_a: dict[str, set[str]] = {}

    def reaches(start: str, goal: str) -> bool:
        stack, seen = [start], set()
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(is_a.get(node, ()))
        return False

    for ref, t in sorted(entities.items()):
        for p in t.inherits:
            parent = (p.schema_name, p.name)
            if parent in entities:
                is_a.setdefault(cid(ref), set()).add(cid(parent))
                declare(Relation(id=make_id("relation", SOURCE, engine, database, "is_a", *ref, *parent),
                                 kind="is_a", sources=[cid(ref)], target=cid(parent), source=source),
                        test="declared_table_inheritance", enforced=True, rely=None,
                        claim=f"{qualified(ref)} inherits from {qualified(parent)}")

    # ---- foreign keys
    n_references = unenforced = 0
    candidates: list[list[str]] = []
    for ref, t in sorted(entities.items()):
        pk = set(t.primary_key.columns) if t.primary_key else None
        key_sets = [set(k.columns) for k in t.unique_keys] + ([pk] if pk else [])
        for fk, target in resolved[ref]:
            cols = set(fk.columns)
            relation = Relation(
                id=make_id("relation", SOURCE, engine, database, "references", *ref, *target,
                           fk.columns or fk.name),
                kind="references", sources=[cid(ref)], target=cid(target),
                predicate=",".join(fk.columns) or fk.name,
                cardinality=None if not cols else ("one_to_one" if cols in key_sets else "many_to_one"),
                optional=any(t.column(c).nullable for c in fk.columns) if cols else None, source=source)
            claim = (f"{qualified(ref)}({','.join(fk.columns)}) references "
                     f"{qualified(target)}({','.join(fk.ref_columns)})" if cols else
                     f"{qualified(ref)} references {qualified(target)} (constraint {fk.name})")
            declare(relation, test="declared_foreign_key", claim=claim, enforced=fk.enforced, rely=fk.rely)
            n_references += 1
            unenforced += not fk.enforced
            if cols and cols == pk and target != ref:
                candidates.append([qualified(ref), qualified(target)])
                child, parent = cid(ref), cid(target)
                if shared_pk_is_a and parent not in is_a.get(child, ()) and not reaches(parent, child):
                    is_a.setdefault(child, set()).add(parent)
                    declare(Relation(id=make_id("relation", SOURCE, engine, database, SHARED_PK_SOURCE,
                                                *ref, *target),
                                     kind="is_a", sources=[child], target=parent,
                                     source=f"{source}:{SHARED_PK_SOURCE}"),
                            test="shared_primary_key", enforced=fk.enforced, rely=fk.rely,
                            claim=f"{qualified(ref)} shares its primary key with {qualified(target)}; "
                                  "read as subtyping by request, which the catalog does not establish")

    # ---- pure join tables
    for ref in sorted(junctions):
        t = tables[ref]
        (fk_a, left), (fk_b, right) = sorted(resolved[ref], key=lambda p: min(t.column(c).position
                                                                              for c in p[0].columns))
        both = fk_a.enforced and fk_b.enforced
        declare(Relation(id=make_id("relation", SOURCE, engine, database, "junction", *ref),
                         kind="references", sources=[cid(left)], target=cid(right), predicate=t.name,
                         cardinality="many_to_many", optional=True, source=source),
                test="declared_junction_table", enforced=both,
                rely=None if fk_a.rely is None and fk_b.rely is None else bool(fk_a.rely and fk_b.rely),
                claim=f"{qualified(ref)} links {qualified(left)} and {qualified(right)}")
        n_references += 1
        unenforced += not both

    graph.validate()
    report = {
        "engine": engine, "database": database, "snapshot_sha256": digest,
        "entities": len(entities), "attributes": n_attributes, "references": n_references,
        "is_a": sum(len(v) for v in is_a.values()),
        "unenforced_references": unenforced,
        "junction_tables": [qualified(r) for r in sorted(junctions)],
        "subtype_candidates": sorted(candidates),
        "dangling_foreign_keys": sorted(dangling),
        "tables_without_keys": sorted(qualified(r) for r, t in entities.items()
                                      if t.kind == "table" and not t.primary_key
                                      and not t.unique_keys and not t.foreign_keys),
        "views_skipped": sum(t.kind == "view" for t in snapshot.tables) if not include_views else 0,
        "notes": list(snapshot.notes),
    }
    return graph, report

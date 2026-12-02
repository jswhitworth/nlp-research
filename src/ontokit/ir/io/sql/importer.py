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

**Several catalogs of the same data can be imported as one graph** (`import_snapshots`).
The typical case is an operational Postgres database, which enforces its keys, and a
Snowflake copy of it, which does not declare them or does not enforce them.

- Tables are matched by schema and table name, ignoring case. A matched table is one
  concept carrying an alias for each catalog. Names are aliases, not identity, so this is
  what the data model already says (plan §2 principle 1).
- Nothing is matched by guessing. `strip_prefixes` and `schema_map` state how names differ
  between catalogs; when tables do not match, the report suggests the setting that would
  match them and leaves the choice to the caller.
- A relation is created once and gets one evidence record per catalog that declares it,
  so a reader can see that a key is enforced in Postgres and only declared, or absent, in
  Snowflake. A key enforced at the source says nothing certain about a copy, which can
  lag or be filtered.
- A relation also records how to join it in each catalog (`Relation.joins`): the tables
  and columns as that catalog spells them. A catalog that does not declare the key gets a
  join only if its matched tables have the columns; otherwise the relation is counted
  under `relations_missing_columns`.
- Snapshots are taken in order: the first that has a table or column names its concept,
  so list the most authoritative catalog first. Ids are the ones a single import of that
  catalog would give.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from ...graph import ConceptGraph
from ...schema import (Concept, ConceptType, Dataset, DirectionType, Evidence, EvidenceLevel,
                       ExternalId, HierarchyNodeType, JoinStep, Label, ManifoldType, PhysicalColumn,
                       PhysicalJoin, PolytopeType, Relation, UntypedType, make_id)
from .snapshot import Column, ForeignKey, SchemaSnapshot, Table

SOURCE = "sql-catalog"
SHARED_PK_SOURCE = "shared-primary-key"
_SEPARATORS = "_-.$"

Ref = tuple[str, str]
Key = tuple  # a merged table's identity while importing


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "-", text.lower()).strip("-") or "db"


def default_graph_name(*snapshots: SchemaSnapshot) -> str:
    engines = list(dict.fromkeys(s.engine for s in snapshots))
    return f"sql-{'-'.join(engines)}-{_slug(snapshots[0].database)}"


def source_name(snapshot: SchemaSnapshot) -> str:
    """How a catalog is named in reports and evidence: `postgres:shop`."""
    return f"{snapshot.engine}:{snapshot.database}"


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
        return PolytopeType(categories=column.enum_values)
    if kind == "time":
        return ManifoldType(metric="circular", intrinsic_dim=1)
    if kind in ("date", "timestamp", "interval") or (kind == "number" and not identifier):
        return ManifoldType(metric="linear", intrinsic_dim=1)
    return UntypedType()


class _Names:
    """How names from different catalogs are compared: ignoring case, after removing any
    of the stated prefixes, with stated schema equivalences."""

    def __init__(self, strip_prefixes: Sequence[str], schema_map: Mapping[str, str] | None):
        self.prefixes = sorted({p.casefold() for p in strip_prefixes if p}, key=len, reverse=True)
        self.schemas = {self._strip(a.casefold()): self._strip(b.casefold())
                        for a, b in (schema_map or {}).items()}

    def _strip(self, name: str) -> str:
        for prefix in self.prefixes:
            if name.startswith(prefix) and len(name) > len(prefix):
                return name[len(prefix):]
        return name

    def table(self, name: str) -> str:
        return self._strip(name.casefold())

    def schema(self, name: str) -> str:
        name = self._strip(name.casefold())
        return self.schemas.get(name, name)


def _qualified(ref: Ref) -> str:
    return f"{ref[0]}.{ref[1]}"


def _is_junction(table: Table, resolved: list[tuple[ForeignKey, Key]], is_referenced: bool) -> bool:
    """A pure join table: exactly two foreign keys, both imported, which between them
    cover every column and share none, on a table nothing else refers to. A join table
    with a payload column (a quantity, a date) stays an entity."""
    if table.kind != "table" or table.inherits or is_referenced:
        return False
    if len(table.foreign_keys) != 2 or len(resolved) != 2:
        return False
    a, b = (set(fk.columns) for fk, _ in resolved)
    return bool(a) and bool(b) and not (a & b) and (a | b) == {c.name for c in table.columns}


def _suggestions(snapshots: Sequence[SchemaSnapshot], names: _Names,
                 unmatched: dict[int, list[Table]]) -> list[str]:
    """Settings that would match tables left unmatched: a prefix to strip, or two schemas
    to treat as one. Suggested, never applied."""
    by_table: dict[int, dict[str, list[Table]]] = {}
    for si, tables in unmatched.items():
        by_table[si] = defaultdict(list)
        for t in tables:
            by_table[si][names.table(t.name)].append(t)
    own_names = {si: {names.table(t.name) for t in snapshots[si].tables} for si in unmatched}
    prefixes: Counter = Counter()
    prefix_example: dict[str, str] = {}
    schemas: Counter = Counter()
    for si, tables in unmatched.items():
        others = [sj for sj in unmatched if sj != si]
        for t in tables:
            name = names.table(t.name)
            for sj in others:
                # The same table name under another schema.
                for other in by_table[sj].get(name, ()):
                    if si < sj and names.schema(t.schema_name) != names.schema(other.schema_name):
                        schemas[(t.schema_name, other.schema_name)] += 1
                # This name is another catalog's name behind a prefix. Not if the whole
                # name is there too (`product_tags` is not `tags` behind `product_`), nor
                # if this catalog has the shorter name as a table of its own.
                if name in by_table[sj]:
                    continue
                for i, ch in enumerate(name[:-1]):
                    rest = name[i + 1:]
                    if ch in _SEPARATORS and rest in by_table[sj] and rest not in own_names[si]:
                        prefix = t.name[:i + 1]
                        prefixes[prefix] += 1
                        prefix_example.setdefault(prefix, f"{t.name} = {by_table[sj][name[i + 1:]][0].name}")
                        break
    out = [f"--schema-map {a}={b}  (the same table name appears in both for {n} table(s))"
           for (a, b), n in sorted(schemas.items(), key=lambda kv: (-kv[1], kv[0]))]
    out += [f"--strip-prefix {prefix}  (would match {n} more table(s), e.g. {prefix_example[prefix]})"
            for prefix, n in sorted(prefixes.items(), key=lambda kv: (-kv[1], kv[0]))]
    return out


def import_snapshot(snapshot: SchemaSnapshot, **options) -> tuple[ConceptGraph, dict]:
    """Build a new graph from one snapshot. See `import_snapshots`."""
    return import_snapshots([snapshot], **options)


def import_snapshots(snapshots: Sequence[SchemaSnapshot], *, graph_name: str | None = None,
                     include_views: bool = False, shared_pk_is_a: bool = False,
                     strip_prefixes: Sequence[str] = (), schema_map: Mapping[str, str] | None = None,
                     ) -> tuple[ConceptGraph, dict]:
    """Build a new graph from one or more snapshots of the same data. Returns the graph
    and a report of what the rules did, including what they could not use.

    `strip_prefixes` are removed from schema and table names before matching (`RO_`,
    `DEV_`); `schema_map` treats two schema names as one (`{"public": "RAW_PG"}`). Both
    affect matching only: aliases keep the exact names.
    """
    if not snapshots:
        raise ValueError("at least one snapshot is needed")
    names = _Names(strip_prefixes, schema_map)
    digests = [s.sha256() for s in snapshots]
    sources = [source_name(s) for s in snapshots]
    graph = ConceptGraph(name=graph_name or default_graph_name(*snapshots))
    datasets = []
    for snap, digest in zip(snapshots, digests):
        datasets.append(Dataset(
            id=make_id("dataset", SOURCE, digest), name=f"{SOURCE}:{source_name(snap)}", sha256=digest,
            n_items=len(snap.tables),
            source=f"{snap.engine} catalog of {snap.database}, read by {snap.extractor}"))
        graph.add(datasets[-1])

    # ---- match tables across catalogs
    members: dict[Key, list[tuple[int, Table]]] = {}
    key_of: dict[tuple[int, Ref], Key] = {}
    ambiguous: list[str] = []
    for si, snap in enumerate(snapshots):
        groups: dict[Key, list[Table]] = defaultdict(list)
        for t in snap.tables:
            if t.kind == "table" or include_views:
                groups[(names.schema(t.schema_name), names.table(t.name))].append(t)
        for key, group in groups.items():
            # Two tables of one catalog that differ only by case or by a stripped prefix
            # are not one concept. The one whose own name it is keeps the name.
            plain = [t for t in group if t.name.casefold() == key[1]]
            keeper = group[0] if len(group) == 1 else (plain[0] if len(plain) == 1 else None)
            for t in group:
                own = key if t is keeper else ("=", si, t.schema_name, t.name)
                if t is not keeper:
                    ambiguous.append(f"{sources[si]} {_qualified(t.ref)}")
                key_of[(si, t.ref)] = own
                members.setdefault(own, []).append((si, t))
    order = sorted(members, key=lambda k: (members[k][0][0], members[k][0][1].ref))

    def owner(key: Key) -> tuple[SchemaSnapshot, Table]:
        si, t = members[key][0]
        return snapshots[si], t

    def cid(key: Key) -> str:
        snap, t = owner(key)
        return table_concept_id(snap, *t.ref)

    def name_of(key: Key) -> str:
        return _qualified(owner(key)[1].ref)

    # ---- resolve foreign keys; a target may be in another snapshot of the same database
    same_db: dict[tuple[str, str], list[int]] = defaultdict(list)
    for si, snap in enumerate(snapshots):
        same_db[(snap.engine, snap.database)].append(si)
    resolved: dict[tuple[int, Ref], list[tuple[ForeignKey, Key]]] = {}
    dangling: list[str] = []
    for key in order:
        for si, t in members[key]:
            snap = snapshots[si]
            resolved[(si, t.ref)] = []
            for fk in t.foreign_keys:
                database = fk.ref_database or snap.database
                where = ([si] if database == snap.database else []) + [
                    sj for sj in same_db[(snap.engine, database)] if sj != si]
                target = next((key_of[(sj, (fk.ref_schema, fk.ref_table))] for sj in where
                               if (sj, (fk.ref_schema, fk.ref_table)) in key_of), None)
                if target is not None:
                    resolved[(si, t.ref)].append((fk, target))
                else:
                    prefix = f"{fk.ref_database}." if fk.ref_database else ""
                    dangling.append(f"{_qualified(t.ref)}({','.join(fk.columns) or fk.name}) -> "
                                    f"{prefix}{fk.ref_schema}.{fk.ref_table}")
    referenced = {target for fks in resolved.values() for _, target in fks}

    # A table's structure is taken from the first catalog that declares keys on it.
    junctions: dict[Key, tuple[int, Table]] = {}
    for key in order:
        described = next(((si, t) for si, t in members[key] if t.foreign_keys), None)
        if described and _is_junction(described[1], resolved[(described[0], described[1].ref)],
                                      key in referenced):
            junctions[key] = described
    entities = [key for key in order if key not in junctions]
    entity_set = set(entities)

    def declare(relation: Relation, si: int, *, test: str, claim: str, enforced: bool,
                rely: bool | None) -> None:
        graph.add(relation, Evidence(
            id=make_id("evidence", SOURCE, digests[si], relation.id, test), subjects=[relation.id],
            claim=claim, test=test, level=EvidenceLevel.L0_PROPOSED, metric="enforced",
            value=1.0 if enforced else 0.0, secondary={} if rely is None else {"rely": float(rely)},
            dataset_id=datasets[si].id, recorded_at=snapshots[si].captured_at))

    def labels_and_aliases(named: list[tuple[int, str, str]]) -> tuple[list[Label], list[ExternalId]]:
        """One label per distinct wording and one alias per catalog, in snapshot order."""
        labels: dict[str, Label] = {}
        aliases: dict[tuple, ExternalId] = {}
        for si, name, path in named:
            snap = snapshots[si]
            labels.setdefault(_words(name), Label(text=_words(name), source=f"{SOURCE}:{snap.engine}"))
            aliases.setdefault((snap.engine, path), ExternalId(scheme=snap.engine, value=path))
        return list(labels.values()), list(aliases.values())

    # ---- entities and their attributes
    n_attributes = 0
    keys_of: dict[Key, list[frozenset]] = {}       # every key any catalog declares, by folded column name
    primary_of: dict[Key, frozenset | None] = {}
    for key in entities:
        snap, t = owner(key)
        labels, aliases = labels_and_aliases(
            [(si, m.name, f"{snapshots[si].database}.{_qualified(m.ref)}") for si, m in members[key]])
        graph.add(Concept(id=cid(key), type=HierarchyNodeType(), labels=labels, aliases=aliases,
                          definition=next((m.comment for _, m in members[key] if m.comment), None),
                          source=f"{SOURCE}:{snap.engine}"))
        keysets, primary, in_fk = [], None, set()
        for si, m in members[key]:
            for k in ([m.primary_key] if m.primary_key else []) + m.unique_keys:
                keysets.append(frozenset(c.casefold() for c in k.columns))
            if primary is None and m.primary_key:
                primary = frozenset(c.casefold() for c in m.primary_key.columns)
            in_fk |= {c.casefold() for fk, _ in resolved[(si, m.ref)] for c in fk.columns}
        keys_of[key], primary_of[key] = keysets, primary
        single_keys = {next(iter(k)) for k in keysets if len(k) == 1}
        parents_imported = any(key_of.get((si, (p.schema_name, p.name))) in entity_set
                               for si, m in members[key] for p in m.inherits)

        columns: dict[str, list[tuple[int, Table, Column]]] = {}
        for si, m in members[key]:
            folded = Counter(c.name.casefold() for c in m.columns)
            for col in m.columns:
                # Two columns of one table that differ only by case stay apart.
                name = col.name.casefold() if folded[col.name.casefold()] == 1 else f"={si}:{col.name}"
                columns.setdefault(name, []).append((si, m, col))
        for name, found in columns.items():
            si, m, col = found[0]
            if name in in_fk or (col.inherited and parents_imported):
                continue  # expressed by a `references` relation, or by the parent's attribute
            col_id = column_concept_id(snapshots[si], *m.ref, col.name)
            labels, aliases = labels_and_aliases(
                [(sj, c.name, f"{snapshots[sj].database}.{_qualified(mj.ref)}.{c.name}") for sj, mj, c in found])
            typed = (attribute_type(c, identifier=name in single_keys) for _, _, c in found)
            stored: dict[str, PhysicalColumn] = {}
            for sj, mj, c in found:
                stored.setdefault(sources[sj], PhysicalColumn(
                    catalog=sources[sj], table=_qualified(mj.ref), column=c.name,
                    data_type=c.data_type, nullable=c.nullable))
            graph.add(
                Concept(id=col_id, labels=labels, aliases=aliases,
                        type=next((t_ for t_ in typed if t_.kind != "untyped"), UntypedType()),
                        definition=next((c.comment for _, _, c in found if c.comment), None),
                        source=f"{SOURCE}:{snapshots[si].engine}"),
                Relation(id=make_id("relation", SOURCE, snapshots[si].engine, snapshots[si].database,
                                    "has_attribute", *m.ref, col.name),
                         kind="has_attribute", sources=[cid(key)], target=col_id,
                         cardinality="one_to_one" if name in single_keys else "many_to_one",
                         optional=col.nullable, columns=sorted(stored.values(), key=lambda c: c.catalog),
                         source=f"{SOURCE}:{snapshots[si].engine}"))
            n_attributes += 1

    # ---- relations: created by the first catalog that declares them, evidenced by each
    declared_by: dict[str, set[int]] = defaultdict(set)   # relation id -> catalogs declaring it
    ends: dict[str, tuple[Key, Key]] = {}
    enforced_somewhere: set[str] = set()

    def record(relation: Relation, si: int, source: Key, target: Key, enforced: bool) -> None:
        declared_by[relation.id].add(si)
        ends[relation.id] = (source, target)
        if enforced:
            enforced_somewhere.add(relation.id)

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

    # declared inheritance
    inherits: dict[tuple[Key, Key], Relation] = {}
    for key in entities:
        for si, m in members[key]:
            for p in m.inherits:
                parent = key_of.get((si, (p.schema_name, p.name)))
                if parent not in entity_set:
                    continue
                snap = snapshots[si]
                relation = inherits.setdefault((key, parent), Relation(
                    id=make_id("relation", SOURCE, snap.engine, snap.database, "is_a", *m.ref,
                               p.schema_name, p.name),
                    kind="is_a", sources=[cid(key)], target=cid(parent), source=f"{SOURCE}:{snap.engine}"))
                is_a.setdefault(cid(key), set()).add(cid(parent))
                declare(relation, si, test="declared_table_inheritance", enforced=True, rely=None,
                        claim=f"{_qualified(m.ref)} inherits from {p.schema_name}.{p.name}")
                record(relation, si, key, parent, True)

    # How a relation is joined in each catalog. A catalog that declares the key gives its
    # own columns; a catalog that only has the matched tables is checked for the columns.
    def member_in(key: Key, si: int) -> Table | None:
        return next((m for sj, m in members[key] if sj == si), None)

    def spelled(table: Table | None, wanted: Sequence[str]) -> list[str] | None:
        """`wanted` as `table` spells them, ignoring case; None if it lacks one."""
        if table is None:
            return None
        by_fold: dict[str, list[str]] = defaultdict(list)
        for c in table.columns:
            by_fold[c.name.casefold()].append(c.name)
        out = []
        for name in wanted:
            found = by_fold.get(name.casefold(), [])
            if name in found:
                out.append(name)
            elif len(found) == 1:
                out.append(found[0])
            else:
                return None
        return out

    missing_columns: Counter = Counter()

    def joins_for(declared: dict[str, list[JoinStep]], source: Key, target: Key, via: Key | None,
                  build) -> list[PhysicalJoin]:
        """`declared` joins by catalog, plus one for every other catalog that has the
        tables and columns. `build(si)` returns that catalog's steps, or None."""
        joins = {catalog: PhysicalJoin(catalog=catalog, steps=steps, declared=True)
                 for catalog, steps in declared.items()}
        for si in range(len(snapshots)):
            needed = [k for k in (source, target, via) if k is not None]
            if sources[si] in joins or not all(member_in(k, si) for k in needed):
                continue
            steps = build(si)
            if steps is None:
                missing_columns[si] += 1
            else:
                joins[sources[si]] = PhysicalJoin(catalog=sources[si], steps=steps, declared=False)
        return [joins[c] for c in sorted(joins)]

    # foreign keys: gather every catalog's declaration of each, then build the relation
    declarations: dict[tuple, list[tuple[int, Table, ForeignKey]]] = {}
    for key in entities:
        for si, m in members[key]:
            for fk, target in resolved[(si, m.ref)]:
                cols = frozenset(c.casefold() for c in fk.columns)
                identity = (key, target, cols or ("named", (fk.name or "").casefold()))
                declarations.setdefault(identity, []).append((si, m, fk))

    candidates: list[list[str]] = []
    for (key, target, _), declared in declarations.items():
        si0, m0, fk0 = declared[0]
        snap = snapshots[si0]
        cols = frozenset(c.casefold() for c in fk0.columns)

        def one_step(si: int, key=key, target=target, fk0=fk0) -> list[JoinStep] | None:
            source_table, target_table = member_in(key, si), member_in(target, si)
            left, right = spelled(source_table, fk0.columns), spelled(target_table, fk0.ref_columns)
            if not left or not right:
                return None
            return [JoinStep(left_table=_qualified(source_table.ref), left_columns=left,
                             right_table=_qualified(target_table.ref), right_columns=right)]

        own: dict[str, list[JoinStep]] = {}
        for si, m, fk in declared:
            if fk.columns:
                own.setdefault(sources[si], [JoinStep(
                    left_table=_qualified(m.ref), left_columns=fk.columns,
                    right_table=f"{fk.ref_schema}.{fk.ref_table}", right_columns=fk.ref_columns)])
        relation = Relation(
            id=make_id("relation", SOURCE, snap.engine, snap.database, "references", *m0.ref,
                       fk0.ref_schema, fk0.ref_table, fk0.columns or fk0.name),
            kind="references", sources=[cid(key)], target=cid(target),
            predicate=",".join(fk0.columns) or fk0.name,
            cardinality=None if not cols else ("one_to_one" if cols in keys_of[key] else "many_to_one"),
            optional=any(m0.column(c).nullable for c in fk0.columns) if cols else None,
            joins=joins_for(own, key, target, None, one_step) if cols else [],
            source=f"{SOURCE}:{snap.engine}")
        for si, m, fk in declared:
            claim = (f"{_qualified(m.ref)}({','.join(fk.columns)}) references "
                     f"{fk.ref_schema}.{fk.ref_table}({','.join(fk.ref_columns)})" if fk.columns else
                     f"{_qualified(m.ref)} references {fk.ref_schema}.{fk.ref_table} "
                     f"(constraint {fk.name})")
            declare(relation, si, test="declared_foreign_key", claim=claim, enforced=fk.enforced,
                    rely=fk.rely)
            record(relation, si, key, target, fk.enforced)
        if cols and cols == primary_of[key] and target != key:
            candidates.append([name_of(key), name_of(target)])
            child, parent = cid(key), cid(target)
            if shared_pk_is_a and parent not in is_a.get(child, ()) and not reaches(parent, child):
                is_a.setdefault(child, set()).add(parent)
                guess = Relation(
                    id=make_id("relation", SOURCE, snap.engine, snap.database, SHARED_PK_SOURCE,
                               *m0.ref, fk0.ref_schema, fk0.ref_table),
                    kind="is_a", sources=[child], target=parent,
                    source=f"{SOURCE}:{snap.engine}:{SHARED_PK_SOURCE}")
                declare(guess, si0, test="shared_primary_key", enforced=fk0.enforced, rely=fk0.rely,
                        claim=f"{_qualified(m0.ref)} shares its primary key with "
                              f"{fk0.ref_schema}.{fk0.ref_table}; read as subtyping by request, "
                              "which the catalog does not establish")
                record(guess, si0, key, target, fk0.enforced)

    # pure join tables: two steps, through the join table
    for key, (si0, t0) in junctions.items():
        (fk_a, left), (fk_b, right) = sorted(
            resolved[(si0, t0.ref)], key=lambda p: min(t0.column(c).position for c in p[0].columns))
        snap = snapshots[si0]

        def declared_pair(si: int, m: Table, left=left, right=right):
            """This catalog's two keys, ordered left then right; None if it lacks them."""
            pair = sorted(resolved[(si, m.ref)], key=lambda p: min(m.column(c).position for c in p[0].columns))
            if len(pair) != 2 or any(not fk.columns for fk, _ in pair):
                return None
            if [t for _, t in pair] == [right, left] and left != right:
                pair.reverse()
            return (pair[0][0], pair[1][0]) if [t for _, t in pair] == [left, right] else None

        def two_steps(si: int, key=key, left=left, right=right, fk_a=fk_a, fk_b=fk_b) -> list[JoinStep] | None:
            link, a, b = member_in(key, si), member_in(left, si), member_in(right, si)
            names = (spelled(a, fk_a.ref_columns), spelled(link, fk_a.columns),
                     spelled(link, fk_b.columns), spelled(b, fk_b.ref_columns))
            if not all(names):
                return None
            return [JoinStep(left_table=_qualified(a.ref), left_columns=names[0],
                             right_table=_qualified(link.ref), right_columns=names[1]),
                    JoinStep(left_table=_qualified(link.ref), left_columns=names[2],
                             right_table=_qualified(b.ref), right_columns=names[3])]

        own = {}
        for si, m in members[key]:
            pair = declared_pair(si, m)
            if pair:
                a, b = pair
                own.setdefault(sources[si], [
                    JoinStep(left_table=f"{a.ref_schema}.{a.ref_table}", left_columns=a.ref_columns,
                             right_table=_qualified(m.ref), right_columns=a.columns),
                    JoinStep(left_table=_qualified(m.ref), left_columns=b.columns,
                             right_table=f"{b.ref_schema}.{b.ref_table}", right_columns=b.ref_columns)])
        relation = Relation(id=make_id("relation", SOURCE, snap.engine, snap.database, "junction", *t0.ref),
                            kind="references", sources=[cid(left)], target=cid(right), predicate=t0.name,
                            cardinality="many_to_many", optional=True,
                            joins=joins_for(own, left, right, key, two_steps), source=f"{SOURCE}:{snap.engine}")
        for si, m in members[key]:
            pair = declared_pair(si, m)
            if not pair:
                continue  # this catalog does not declare both sides
            a, b = pair
            both = a.enforced and b.enforced
            declare(relation, si, test="declared_junction_table", enforced=both,
                    rely=None if a.rely is None and b.rely is None else bool(a.rely and b.rely),
                    claim=f"{_qualified(m.ref)} links {name_of(left)} and {name_of(right)}")
            record(relation, si, left, right, both)

    graph.validate()

    # ---- report
    in_catalog = {key: {si for si, _ in members[key]} for key in order}
    n_is_a = sum(r.kind == "is_a" for r in graph.relations.values())
    report = {
        "sources": [{"source": sources[si], "engine": snap.engine, "database": snap.database,
                     "snapshot_sha256": digests[si], "tables": sum(1 for k in order if si in in_catalog[k]),
                     "notes": list(snap.notes)} for si, snap in enumerate(snapshots)],
        "entities": len(entities), "attributes": n_attributes,
        "references": len(declared_by) - n_is_a, "is_a": n_is_a,
        "unenforced_references": sum(1 for rid in declared_by if rid not in enforced_somewhere
                                     and graph.relations[rid].kind == "references"),
        "junction_tables": sorted(name_of(k) for k in junctions),
        "subtype_candidates": sorted(candidates),
        "dangling_foreign_keys": sorted(dangling),
        "tables_without_keys": sorted(
            name_of(k) for k in entities
            if all(m.kind == "table" for _, m in members[k])
            and not any(m.primary_key or m.unique_keys or m.foreign_keys for _, m in members[k])),
        "views_skipped": sum(t.kind == "view" for s in snapshots for t in s.tables) if not include_views else 0,
        "notes": [f"{sources[si]}: {note}" if len(snapshots) > 1 else note
                  for si, snap in enumerate(snapshots) for note in snap.notes],
    }
    if len(snapshots) > 1:
        unmatched = {si: [m for k in order if in_catalog[k] == {si} for _, m in members[k]]
                     for si in range(len(snapshots))}
        report["merge"] = {
            "matched_tables": sum(len(in_catalog[k]) > 1 for k in order),
            "unmatched_tables": {sources[si]: sorted(_qualified(m.ref) for m in tables)
                                 for si, tables in unmatched.items()},
            "ambiguous_names": sorted(ambiguous),
            "relations_agreed": sum(len(v) > 1 for v in declared_by.values()),
            # Relations a catalog does not declare but can join: its tables have the columns.
            "relations_gained": {
                sources[si]: sum(1 for r in graph.relations.values()
                                 if any(j.catalog == sources[si] and not j.declared for j in r.joins))
                for si in range(len(snapshots))},
            # Relations between a catalog's tables whose key columns it does not have.
            "relations_missing_columns": {sources[si]: missing_columns[si] for si in range(len(snapshots))},
            "suggestions": _suggestions(snapshots, names, unmatched),
        }
    return graph, report

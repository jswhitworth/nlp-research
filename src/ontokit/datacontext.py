"""Turn a graph seeded from database catalogs into context for an LLM session.

Three things, for one preferred catalog (the one the session will query):

- `DataModel.data_map`: a short document for the start of a session: each table, what it
  is, its columns and how it joins to its neighbours, cut to a token budget.
- `DataModel.find`, `describe`, `join_path`: lookups for the detail the map leaves out,
  exposed as MCP tools by `ontokit.data_mcp_server`.

The split follows from the context budget: a map small enough to load every time cannot
list every column of a large database, so depth is fetched on demand.

Everything here reports what catalogs declare. A key is described as enforced only where
a database guarantees it; a key declared without enforcement, or carried over from another
catalog, is labelled as such so the model can say so. Nothing was tested against the data.

All of this is our design (*speculative*). The corpus supports the idea only by analogy:
putting the existing model in the prompt makes an LLM translate into its vocabulary
(word-to-world-models#48), and stating concepts and their dependencies explicitly made
generated programs more faithful (open-world-cognition#4).
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .ir.graph import ConceptGraph
from .ir.schema import JoinStep, Relation

CATALOG_PREFIX = "sql-catalog:"
DEFAULT_BUDGET = 6000
#: Rough: English and identifiers average about four characters a token.
CHARS_PER_TOKEN = 4

_ARROW = {"one_to_one": "1:1", "many_to_one": "N:1", "one_to_many": "1:N", "many_to_many": "N:N"}
_WORDS = {"one_to_one": "one to one", "many_to_one": "many to one", "one_to_many": "one to many",
          "many_to_many": "many to many"}


class DataContextError(ValueError):
    pass


@dataclass(frozen=True)
class Column:
    name: str                          # as the preferred catalog spells it, else another's
    stored: dict[str, tuple[str, str]]  # catalog -> (column, data type)
    kind: str                          # boolean, enum, number or date, time of day, other
    values: list[str] | None
    definition: str | None
    key: bool
    optional: bool | None


@dataclass
class Link:
    """A `references` relation seen from one of its ends."""

    relation: Relation
    other: str                 # entity id at the far end
    forward: bool              # True: this entity is the relation's source
    declared: list[tuple[str, bool]] = field(default_factory=list)   # (catalog, enforced)

    @property
    def cardinality(self) -> str | None:
        c = self.relation.cardinality
        if c is None or self.forward or c in ("one_to_one", "many_to_many"):
            return c
        return "one_to_many"


@dataclass
class Entity:
    id: str
    label: str
    labels: list[str]
    definition: str | None
    tables: dict[str, str]             # catalog -> database.schema.table
    columns: list[Column] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)


def _stem(token: str) -> str:
    """Enough to match a singular with its plural: `customers` and `customer`."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.split(r"[^a-z0-9]+", text.casefold()) if t]


def _kind(concept) -> tuple[str, list[str] | None]:
    t = concept.type
    if t.kind == "direction":
        return "boolean", None
    if t.kind == "polytope":
        return "enum", t.categories
    if t.kind == "manifold":
        return ("time of day" if t.metric == "circular" else "number or date"), None
    return "other", None


class DataModel:
    """A database-seeded graph, arranged for lookup. `prefer` names the catalog whose
    table and column names are shown first: a catalog (`snowflake:ANALYTICS`) or an
    engine (`snowflake`). Default: the catalog with the most tables."""

    def __init__(self, graph: ConceptGraph, prefer: str | None = None):
        self.graph = graph
        self.catalogs = sorted(d.name.removeprefix(CATALOG_PREFIX) for d in graph.datasets.values()
                               if d.name.startswith(CATALOG_PREFIX))
        if not self.catalogs:
            raise DataContextError(f"graph {graph.name!r} was not built from a database catalog "
                                   "(see `ontokit sql import`)")
        attribute_ids = {r.target for r in graph.relations.values() if r.kind == "has_attribute"}
        self.entities: dict[str, Entity] = {}
        for cid, c in graph.concepts.items():
            if cid in attribute_ids or not c.source.startswith(CATALOG_PREFIX):
                continue
            tables = {}
            for alias in c.aliases:
                for catalog in self.catalogs:
                    engine, database = catalog.split(":", 1)
                    if alias.scheme == engine and alias.value.startswith(database + "."):
                        tables.setdefault(catalog, alias.value)
            labels = [label.text for label in c.labels]
            self.entities[cid] = Entity(id=cid, label=labels[0] if labels else cid, labels=labels,
                                        definition=c.definition, tables=tables)
        counts = {c: sum(c in e.tables for e in self.entities.values()) for c in self.catalogs}
        self.prefer = self._pick(prefer, counts)

        enforced: dict[str, list[tuple[str, bool]]] = defaultdict(list)
        for e in graph.evidence.values():
            if e.metric == "enforced" and e.dataset_id in graph.datasets:
                catalog = graph.datasets[e.dataset_id].name.removeprefix(CATALOG_PREFIX)
                for subject in e.subjects:
                    enforced[subject].append((catalog, bool(e.value)))
        self.catalog_keys = {c: [0, 0] for c in self.catalogs}   # declared, enforced
        for r in sorted(graph.relations.values(), key=lambda r: r.id):
            source = self.entities.get(r.sources[0])
            if r.kind == "has_attribute" and source:
                concept = graph.concepts[r.target]
                stored = {c.catalog: (c.column, c.data_type) for c in r.columns}
                if not stored:
                    continue
                kind, values = _kind(concept)
                name = (stored.get(self.prefer) or next(iter(stored.values())))[0]
                source.columns.append(Column(name=name, stored=stored, kind=kind, values=values,
                                             definition=concept.definition, key=r.cardinality == "one_to_one",
                                             optional=r.optional))
            elif r.kind == "references" and source and r.target in self.entities:
                declared = sorted(enforced.get(r.id, []), key=lambda d: (not d[1], d[0]))
                for catalog, is_enforced in declared:
                    self.catalog_keys[catalog][0] += 1
                    self.catalog_keys[catalog][1] += is_enforced
                source.links.append(Link(relation=r, other=r.target, forward=True, declared=declared))
                if r.target != r.sources[0]:
                    self.entities[r.target].links.append(
                        Link(relation=r, other=r.sources[0], forward=False, declared=declared))
            elif r.kind == "is_a" and source and r.target in self.entities:
                source.parents.append(r.target)
                self.entities[r.target].children.append(r.sources[0])
        for e in self.entities.values():
            e.columns.sort(key=lambda c: (not c.key, c.name.casefold()))
            e.links.sort(key=lambda k: (not k.forward, self.entities[k.other].label, k.relation.predicate or ""))

    def _pick(self, prefer: str | None, counts: dict[str, int]) -> str:
        if prefer is None:
            return max(self.catalogs, key=lambda c: (counts[c], c))
        matches = [c for c in self.catalogs if c == prefer or c.split(":", 1)[0] == prefer]
        if len(matches) != 1:
            raise DataContextError(f"--prefer {prefer!r} names {len(matches)} of this graph's catalogs "
                                   f"({', '.join(self.catalogs)}); give one of them")
        return matches[0]

    # ------------------------------------------------------------------- naming

    def table(self, e: Entity, catalog: str | None = None) -> str | None:
        return e.tables.get(catalog or self.prefer)

    def _shown_table(self, e: Entity) -> str:
        """The table to show for an entity: in the preferred catalog, else marked."""
        if self.prefer in e.tables:
            return e.tables[self.prefer]
        catalog, table = sorted(e.tables.items())[0]
        return f"{table} (only in {catalog})"

    def _join(self, link: Link) -> tuple[str, list[JoinStep]] | None:
        """The relation's join in the preferred catalog, else in another one."""
        joins = {j.catalog: j for j in link.relation.joins}
        if not joins:
            return None
        catalog = self.prefer if self.prefer in joins else sorted(joins)[0]
        return catalog, joins[catalog].steps

    def _on(self, link: Link) -> tuple[list[str], str | None, str | None]:
        """`(conditions, via table, catalog if not the preferred one)` for a link, written
        from this entity's side."""
        found = self._join(link)
        if found is None:
            return [], None, None
        catalog, steps = found
        database = catalog.split(":", 1)[1]
        steps = list(steps) if link.forward else [
            JoinStep(left_table=s.right_table, left_columns=s.right_columns,
                     right_table=s.left_table, right_columns=s.left_columns) for s in reversed(steps)]
        conditions = [f"{database}.{s.left_table}.{a} = {database}.{s.right_table}.{b}"
                      for s in steps for a, b in zip(s.left_columns, s.right_columns)]
        via = f"{database}.{steps[0].right_table}" if len(steps) == 2 else None
        return conditions, via, (None if catalog == self.prefer else catalog)

    def _trust(self, link: Link) -> str:
        enforced = [c for c, ok in link.declared if ok]
        declared = [c for c, ok in link.declared if not ok]
        parts = ([f"enforced in {', '.join(enforced)}"] if enforced else []) + (
            [f"declared in {', '.join(declared)}, not enforced"] if declared else [])
        return "; ".join(parts) or "not declared by any catalog"

    def _short_on(self, link: Link) -> str:
        """`CUSTOMER_ID = ID`, or `via T` for a join table: the map's compact form."""
        found = self._join(link)
        if found is None:
            return f"({link.relation.predicate}; columns not recorded)"
        _, steps = found
        if len(steps) == 2:
            return f"via {steps[0].right_table.split('.', 1)[-1]}"
        s = steps[0]
        pairs = zip(s.left_columns, s.right_columns) if link.forward else zip(s.right_columns, s.left_columns)
        return "on " + " and ".join(f"{a} = {b}" for a, b in pairs)

    # ------------------------------------------------------------------ lookups

    def resolve(self, name: str) -> Entity:
        """An entity by concept id, alias (`snowflake:ANALYTICS.PUBLIC.ORDERS`), table name
        with or without database and schema, or label. Case is ignored."""
        name = name.strip()
        if name in self.entities:
            return self.entities[name]
        folded = name.casefold()
        tiers: list[set[str]] = [set(), set(), set()]
        for e in self.entities.values():
            for catalog, table in e.tables.items():
                engine = catalog.split(":", 1)[0]
                parts = table.casefold().split(".")
                if folded in (table.casefold(), f"{engine}:{table}".casefold()):
                    tiers[0].add(e.id)
                if folded in (".".join(parts[-2:]), parts[-1]):
                    tiers[1].add(e.id)
            if folded in {label.casefold() for label in e.labels} | {
                    label.casefold().replace(" ", "_") for label in e.labels}:
                tiers[2].add(e.id)
        for found in tiers:
            if len(found) == 1:
                return self.entities[next(iter(found))]
            if len(found) > 1:
                options = sorted(self._shown_table(self.entities[i]) for i in found)
                raise DataContextError(f"{name!r} names {len(found)} tables: {', '.join(options)}. "
                                       "Give the full table name.")
        near = [r["table"] for r in self.find(name, limit=5) if r["kind"] == "table"]
        raise DataContextError(f"no table {name!r}." + (f" Closest: {', '.join(near)}." if near else "")
                               + " Use `find` to search.")

    def find(self, query: str, limit: int = 10) -> list[dict]:
        """Tables and columns whose name, definition or allowed values match the query's
        words. Best first."""
        wanted = _tokens(query)
        if not wanted:
            return []

        def score(names: list[str], definition: str | None, values: list[str] | None) -> float:
            name_tokens = [t for n in names for t in _tokens(n)]
            other = _tokens(definition or "") + [t for v in values or [] for t in _tokens(v)]
            total = 0.0
            for w in wanted:
                if w in name_tokens:
                    total += 3
                elif any(len(w) >= 3 and len(t) >= 3 and (w in t or t in w) for t in name_tokens):
                    total += 2
                elif w in other:
                    total += 1
                else:
                    total -= 0.5
            if "".join(wanted) in ("".join(_tokens(n)) for n in names):
                total += 2      # the whole query is the whole name
            return total

        rows = []
        for e in self.entities.values():
            s = score(e.labels + [t.split(".")[-1] for t in e.tables.values()], e.definition, None)
            if s > 0:
                rows.append((s, 0, {"kind": "table", "name": e.label, "table": self._shown_table(e),
                                    "definition": e.definition}))
            for c in e.columns:
                s = score([c.name], c.definition, c.values)
                if s > 0:
                    rows.append((s, 1, {"kind": "column", "name": c.name, "table": self._shown_table(e),
                                        "type": self._column_type(c), "values": c.values,
                                        "definition": c.definition}))
        rows.sort(key=lambda r: (-r[0], r[1], r[2]["table"], r[2]["name"]))
        return [{k: v for k, v in row.items() if v is not None} for _, _, row in rows[:limit]]

    def _column_type(self, c: Column) -> str:
        stored = c.stored.get(self.prefer) or next(iter(c.stored.values()))
        return stored[1]

    def describe(self, name: str) -> dict:
        """Everything recorded about one table."""
        e = self.resolve(name)
        columns = []
        for c in e.columns:
            also = {cat: col for cat, (col, _) in c.stored.items() if cat != self.prefer and col != c.name}
            columns.append({k: v for k, v in {
                "name": c.name, "type": self._column_type(c), "key": c.key or None,
                "nullable": c.optional, "values": c.values, "definition": c.definition,
                "only_in": sorted(c.stored) if self.prefer not in c.stored else None,
                "named_elsewhere": also or None}.items() if v is not None})
        joins = []
        for link in e.links:
            on, via, elsewhere = self._on(link)
            other = self.entities[link.other]
            joins.append({k: v for k, v in {
                "to": other.label, "to_table": self._shown_table(other),
                "direction": "this table holds the key" if link.forward else "the other table holds the key",
                "on": on or None, "via": via, "relationship": _WORDS.get(link.cardinality),
                "optional": link.relation.optional if link.forward else None,
                "trust": self._trust(link),
                "note": f"join columns are as named in {elsewhere}; {self.prefer} lacks them" if elsewhere
                else ("the catalogs name the two tables but not the columns" if not on else None),
            }.items() if v is not None})
        return {k: v for k, v in {
            "name": e.label, "also_called": e.labels[1:] or None, "definition": e.definition,
            "table": self._shown_table(e), "tables": e.tables, "columns": columns, "joins": joins,
            "is_a": [self.entities[p].label for p in e.parents] or None,
            "subtypes": [self.entities[c].label for c in e.children] or None,
            "note": "Join columns are listed under joins, not columns.",
        }.items() if v is not None}

    def join_path(self, start: str, end: str, max_joins: int = 4, max_paths: int = 6) -> dict:
        """Every shortest chain of declared relations from one table to another."""
        a, b = self.resolve(start), self.resolve(end)
        if a.id == b.id:
            loops = [[k] for k in a.links if k.other == a.id and k.forward]
            paths = loops
        else:
            paths, frontier, depth = [], deque([(a.id, [])]), {a.id: 0}
            while frontier:
                node, path = frontier.popleft()
                if paths and len(path) >= len(paths[0]):
                    break
                if len(path) >= max_joins:
                    continue
                for link in self.entities[node].links:
                    if depth.get(link.other, len(path) + 1) < len(path) + 1:
                        continue        # reached sooner another way
                    depth[link.other] = len(path) + 1
                    if link.other == b.id:
                        paths.append(path + [link])
                    elif len(frontier) < 50_000:   # a bound, for very dense schemas
                        frontier.append((link.other, path + [link]))
        out = []
        for path in paths[:max_paths]:
            steps, here = [], a
            for link in path:
                on, via, elsewhere = self._on(link)
                other = self.entities[link.other]
                steps.append({k: v for k, v in {
                    "from": self._shown_table(here), "to": self._shown_table(other), "on": on or None,
                    "via": via, "relationship": _WORDS.get(link.cardinality),
                    "multiplies_rows": link.cardinality in ("one_to_many", "many_to_many") or None,
                    "trust": self._trust(link),
                    "note": f"join columns are as named in {elsewhere}; {self.prefer} lacks them" if elsewhere
                    else ("the catalogs name the two tables but not the columns" if not on else None),
                }.items() if v is not None})
                here = other
            out.append({"joins": len(path), "steps": steps})
        result: dict = {"from": self._shown_table(a), "to": self._shown_table(b), "paths": out}
        if not out:
            result["note"] = (f"No chain of declared relations within {max_joins} joins. The tables may "
                              "still be related by a key no catalog declares.")
        elif len(paths) > 1:
            result["note"] = (f"{len(paths)} different ways to join these tables. They mean different "
                              "things; choose by the columns in `on`, or ask which is meant.")
        if a.id == b.id and out:
            result["note"] = "A table joined to itself: give one side an alias."
        return result

    # ---------------------------------------------------------------- data map

    def _header(self) -> list[str]:
        lines = [f"# Data map: {self.graph.name}", "",
                 "Built from database catalogs: structure and declared keys only, no row data. "
                 "Nothing here was checked against the data."]
        for catalog in self.catalogs:
            declared, enforced = self.catalog_keys[catalog]
            tables = sum(catalog in e.tables for e in self.entities.values())
            lines.append(f"- {catalog}: {tables} tables; declares {declared} relations, enforces {enforced}")
        lines += ["",
                  f"Table and column names are as written in {self.prefer}. "
                  "`-> T on A = B` is a join from this table's column A to T's column B, with its "
                  "cardinality (N:1 means many rows here per row there). `[enforced in X]` means "
                  "database X guarantees the key; `[declared ..., not enforced]` means nobody checks it. "
                  "A key enforced only in another catalog is a strong hint about this one, not a guarantee."]
        return lines

    def _entity_block(self, e: Entity, level: int) -> list[str]:
        if level == 0:
            return [f"- {e.label}: {self._shown_table(e)}"]
        lines = [f"## {e.label}: {self._shown_table(e)}"]
        if e.definition:
            lines.append(e.definition if level >= 2 else e.definition.split(". ")[0])
        if level >= 2 and e.columns:
            def shown(c: Column) -> str:
                if level < 3:
                    return c.name
                detail = "enum: " + " | ".join(c.values) if c.values else self._column_type(c)
                extra = (", key" if c.key else "") + (f": {c.definition}" if c.definition else "")
                return f"{c.name} ({detail}{extra})"
            lines.append("Columns: " + ", ".join(shown(c) for c in e.columns))
        for link in e.links:
            if not link.forward:
                continue
            other = self.entities[link.other]
            card = _ARROW.get(link.cardinality, "?")
            optional = ", optional" if link.relation.optional and link.cardinality != "many_to_many" else ""
            lines.append(f"-> {other.label} {self._short_on(link)} ({card}{optional}) [{self._trust(link)}]")
        incoming = sorted({self.entities[k.other].label for k in e.links if not k.forward})
        if incoming:
            lines.append("Referenced by: " + ", ".join(incoming))
        if e.parents:
            lines.append("Is a kind of: " + ", ".join(self.entities[p].label for p in e.parents))
        return lines

    _TOOLS = ("Use the tools for more: `find` (search tables and columns), `describe` (one table "
              "in full), `join_path` (how to join two tables).")
    LEVELS = {3: "columns with types", 2: "column names", 1: "joins only", 0: "table list"}

    def _ordered(self) -> list[Entity]:
        """Most connected first, so that what a short map cuts is the least connected."""
        return sorted(self.entities.values(), key=lambda e: (-len(e.links), e.label, e.id))

    def render(self, level: int) -> str:
        """The whole map at one level of detail (see `LEVELS`)."""
        body: list[str] = []
        for e in self._ordered():
            body += self._entity_block(e, level) + ([""] if level else [])
        head = self._header() + ["", self._TOOLS, ""] + (["## Tables"] if level == 0 else [])
        return "\n".join(head + body).rstrip() + "\n"

    def data_map(self, budget: int = DEFAULT_BUDGET) -> tuple[str, dict]:
        """The map as Markdown, at the richest level of detail that fits `budget` tokens
        (estimated), and what was chosen. If even a bare list of tables is too long, the
        least connected tables are left out and the map says how many."""
        order = self._ordered()
        for level in (3, 2, 1, 0):
            text = self.render(level)
            if len(text) / CHARS_PER_TOKEN <= budget:
                break
        shown = len(order)
        if len(text) / CHARS_PER_TOKEN > budget:
            head = "\n".join(self._header() + ["", self._TOOLS, "", "## Tables"])
            room = budget * CHARS_PER_TOKEN - len(head) - 120
            lines, used = [], 0
            for e in order:
                line = self._entity_block(e, 0)[0]
                if used + len(line) + 1 > room:
                    break
                lines.append(line)
                used += len(line) + 1
            shown = len(lines)
            text = "\n".join([head] + lines + [
                f"... and {len(order) - shown} more tables, the least connected. Use `find` to reach them."]) + "\n"
        return text, {
            "detail": self.LEVELS[level], "tables": len(order), "tables_shown": shown,
            "estimated_tokens": round(len(text) / CHARS_PER_TOKEN), "budget": budget, "prefer": self.prefer}

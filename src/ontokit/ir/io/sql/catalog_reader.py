#!/usr/bin/env python3
"""Read a database catalog into a snapshot file. One file, standard library only.

This file is two things at once:

- a **standalone script**, so that someone asked for a snapshot needs this file and their
  database's driver, and nothing else from the project:

      python catalog_reader.py --engine snowflake --connection NAME --database DB --schema S -o snapshot.json
      python catalog_reader.py --engine snowflake --database DB --schema S --dry-run

- the module behind `ontokit sql snapshot`, so there is one implementation.

It must therefore import nothing outside the standard library at module level and use no
relative imports. Drivers are imported only inside `connect`. A test enforces this.

**It only reads the catalog.** Every statement is a catalog `SELECT` or a `SHOW`; no
table's rows are queried. `--dry-run` prints every statement it can send and connects to
nothing.

What a snapshot holds: database, schema, table, view and column names; column types and
nullability; primary, unique and foreign keys and whether each is enforced; table and
column comments. `enforced` means the engine guarantees the constraint for every row. It
is false for a constraint that is only declared: every primary, unique and foreign key on
a standard Snowflake table, and a Postgres constraint that is NOT VALID or NOT ENFORCED.

What was verified, and how:

- **DuckDB**: run in the tests against an in-memory database.
- **Postgres**: reads `pg_catalog`, not `information_schema`, because the latter hides
  constraints on tables the role does not own, the usual case for a read-only role. Run
  against a local PostgreSQL 14 in the tests. `conenforced` exists only in newer servers
  and is read through `to_jsonb`, so the query also runs where the column is absent.
- **Snowflake**: *not run against a live account.* The statements follow Snowflake's
  documentation for `INFORMATION_SCHEMA.TABLES`, `COLUMNS`, `TABLE_CONSTRAINTS`,
  `REFERENTIAL_CONSTRAINTS` and `SHOW PRIMARY KEYS`. Snowflake documents no tabular source
  for the *columns* of foreign and unique keys; `SHOW IMPORTED KEYS` and `SHOW UNIQUE
  KEYS` provide them but are undocumented, so their output is matched by column name and,
  if either is unavailable, foreign keys are recorded between tables without columns and
  the snapshot's `notes` say so.

Works on Python 3.9 or later.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

READER_VERSION = "1"
FORMAT_VERSION = 1
ENGINES = ("snowflake", "postgres", "duckdb")


class ExtractError(RuntimeError):
    pass


class ConnectError(RuntimeError):
    pass


# -------------------------------------------------------------------------- types

_TYPE_WORDS: Dict[str, str] = {
    **dict.fromkeys(("boolean", "bool"), "boolean"),
    **dict.fromkeys(("smallint", "integer", "int", "int2", "int4", "int8", "bigint", "tinyint",
                     "byteint", "hugeint", "uhugeint", "utinyint", "usmallint", "uinteger",
                     "ubigint", "numeric", "decimal", "number", "real", "float", "float4",
                     "float8", "double", "money", "smallserial", "serial", "bigserial"), "number"),
    "date": "date",
    **dict.fromkeys(("time", "timetz"), "time"),
    "interval": "interval",
    **dict.fromkeys(("character", "varchar", "char", "nvarchar", "nchar", "text", "string",
                     "bpchar", "citext", "name"), "text"),
    **dict.fromkeys(("json", "jsonb", "variant", "object", "map", "struct"), "json"),
    **dict.fromkeys(("bytea", "binary", "varbinary", "blob"), "binary"),
    "uuid": "uuid",
    **dict.fromkeys(("array", "list"), "array"),
    **dict.fromkeys(("geography", "geometry", "point", "polygon", "line", "lseg", "box", "path",
                     "circle"), "spatial"),
}


def classify_type(data_type: str) -> str:
    """Coarse class of an engine's type name, e.g. `numeric(10,2)`, `TIMESTAMP_NTZ`,
    `character varying(255)`, `integer[]`. Unknown names are `other`."""
    t = data_type.strip().lower()
    if t.endswith("]"):
        return "array"
    word = re.split(r"[\s(]", t, maxsplit=1)[0]
    if word.startswith(("timestamp", "datetime")):
        return "timestamp"
    if word == "enum":
        return "enum"
    return _TYPE_WORDS.get(word, "other")


# ----------------------------------------------------------------------- assembly


def _query(conn: Any, sql: str) -> List[Dict[str, Any]]:
    """Run one statement and return rows as dicts keyed by lower-cased column name."""
    cur = conn.cursor()
    try:
        cur.execute(sql)
        names = [d[0].lower() for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]
    finally:
        cur.close()


def _key(k: dict) -> dict:
    return {"name": k.get("name"), "columns": list(k["columns"]), "enforced": bool(k["enforced"]),
            "rely": k.get("rely")}


def _assemble(*, engine: str, database: str, captured_at: Optional[datetime],
              tables: Iterable[dict], columns: Iterable[dict], keys: Iterable[dict],
              foreign_keys: Iterable[dict], inherits: Iterable[dict] = (),
              schemas: Optional[Sequence[str]] = None, notes: Sequence[str] = ()) -> dict:
    """Build a snapshot (plain data, the JSON that is written) from flat rows. Output
    order is fixed (tables by schema and name, columns by position, keys by their
    columns), so the same catalog gives the same content apart from `captured_at`."""
    wanted = set(schemas) if schemas else None
    kept = {(t["schema_name"], t["name"]): t for t in tables
            if wanted is None or t["schema_name"] in wanted}
    if wanted is not None:
        missing = sorted(wanted - {s for s, _ in kept})
        if missing:
            raise ExtractError(f"no tables found in schema(s) {missing} of {database!r} "
                               "(names are case-sensitive)")

    cols: Dict[tuple, List[dict]] = defaultdict(list)
    for c in columns:
        cols[(c["schema_name"], c["table_name"])].append(c)
    pks: Dict[tuple, dict] = {}
    uniques: Dict[tuple, Dict[tuple, dict]] = defaultdict(dict)
    for k in keys:
        ref = (k["schema_name"], k["table_name"])
        if k["primary"]:
            pks[ref] = _key(k)
        else:
            uniques[ref].setdefault(tuple(sorted(k["columns"])), _key(k))
    fks: Dict[tuple, List[dict]] = defaultdict(list)
    for f in foreign_keys:
        ref_db = f.get("ref_database")
        fks[(f["schema_name"], f["table_name"])].append({
            "name": f.get("name"), "columns": list(f["columns"]),
            "ref_database": None if ref_db in (None, database) else ref_db,
            "ref_schema": f["ref_schema"], "ref_table": f["ref_table"],
            "ref_columns": list(f["ref_columns"]), "enforced": bool(f["enforced"]), "rely": f.get("rely")})
    parents: Dict[tuple, List[dict]] = defaultdict(list)
    for i in inherits:
        parents[(i["schema_name"], i["table_name"])].append(
            {"schema_name": i["parent_schema"], "name": i["parent_table"]})

    out = []
    for ref, t in sorted(kept.items()):
        pk = pks.get(ref)
        pk_cols = tuple(sorted(pk["columns"])) if pk else None
        table_columns = []
        for position, c in enumerate(sorted(cols.get(ref, ()), key=lambda c: c["position"]), start=1):
            values = list(c.get("enum_values") or []) or None
            data_type = str(c["data_type"])
            table_columns.append({
                "name": c["name"], "position": position, "data_type": data_type,
                "type_class": c.get("type_class") or ("enum" if values else classify_type(data_type)),
                "nullable": bool(c["nullable"]), "comment": c.get("comment") or None,
                "enum_values": values, "inherited": bool(c.get("inherited", False))})
        out.append({
            "schema_name": ref[0], "name": ref[1], "kind": t["kind"], "comment": t.get("comment") or None,
            "columns": table_columns, "primary_key": pk,
            "unique_keys": [k for cols_, k in sorted(uniques.get(ref, {}).items()) if cols_ != pk_cols],
            "foreign_keys": sorted(fks.get(ref, ()), key=lambda f: (f["columns"], f["name"] or "")),
            "inherits": sorted(parents.get(ref, ()), key=lambda p: (p["schema_name"], p["name"])),
        })
    when = captured_at or datetime.now(timezone.utc).replace(microsecond=0)
    return {"format_version": FORMAT_VERSION, "engine": engine, "database": database,
            "captured_at": when.isoformat(), "extractor": f"ontokit-catalog-reader {READER_VERSION}",
            "notes": list(notes), "tables": out}


# ------------------------------------------------------------------------- duckdb


def _duckdb_enum_values(data_type: str) -> Optional[List[str]]:
    if not data_type.upper().startswith("ENUM("):
        return None
    return [v.replace("''", "'") for v in re.findall(r"'((?:[^']|'')*)'", data_type)]


def extract_duckdb(conn: Any, *, schemas: Optional[Sequence[str]] = None,
                   captured_at: Optional[datetime] = None) -> dict:
    """The current DuckDB database. DuckDB enforces its keys."""
    here = "database_name = current_database() AND NOT internal"
    database = _query(conn, "SELECT current_database() AS database_name")[0]["database_name"]
    tables = [{"schema_name": r["schema_name"], "name": r["table_name"], "kind": "table",
               "comment": r["comment"]}
              for r in _query(conn, f"SELECT schema_name, table_name, comment FROM duckdb_tables() "
                                    f"WHERE {here} AND NOT temporary")]
    tables += [{"schema_name": r["schema_name"], "name": r["view_name"], "kind": "view",
                "comment": r["comment"]}
               for r in _query(conn, f"SELECT schema_name, view_name, comment FROM duckdb_views() "
                                     f"WHERE {here} AND NOT temporary")]
    columns = [{"schema_name": r["schema_name"], "table_name": r["table_name"], "name": r["column_name"],
                "position": r["column_index"], "data_type": r["data_type"], "nullable": r["is_nullable"],
                "comment": r["comment"], "enum_values": _duckdb_enum_values(r["data_type"])}
               for r in _query(conn, "SELECT schema_name, table_name, column_name, column_index, data_type, "
                                     f"is_nullable, comment FROM duckdb_columns() WHERE {here}")]
    keys, fks = [], []
    for r in _query(conn, "SELECT schema_name, table_name, constraint_type, constraint_name, "
                          "constraint_column_names, referenced_table, referenced_column_names "
                          "FROM duckdb_constraints() WHERE database_name = current_database() "
                          "AND constraint_type IN ('PRIMARY KEY', 'UNIQUE', 'FOREIGN KEY')"):
        base = {"schema_name": r["schema_name"], "table_name": r["table_name"],
                "name": r["constraint_name"], "columns": r["constraint_column_names"], "enforced": True}
        if r["constraint_type"] == "FOREIGN KEY":
            # DuckDB reports no schema for the referenced table; it is the table's own.
            fks.append({**base, "ref_schema": r["schema_name"], "ref_table": r["referenced_table"],
                        "ref_columns": r["referenced_column_names"]})
        else:
            keys.append({**base, "primary": r["constraint_type"] == "PRIMARY KEY"})
    return _assemble(engine="duckdb", database=database, captured_at=captured_at, tables=tables,
                     columns=columns, keys=keys, foreign_keys=fks, schemas=schemas)


# ----------------------------------------------------------------------- postgres

#: Ordinary, partitioned and foreign tables, views and materialized views, outside the
#: system schemas. Partitions are storage, not concepts, so they are left out.
_PG_RELATIONS = ("c.relkind IN ('r', 'p', 'f', 'v', 'm') AND NOT c.relispartition "
                 "AND n.nspname <> 'information_schema' AND n.nspname !~ '^pg_'")

_PG_TABLES = f"""
SELECT n.nspname::text AS schema_name, c.relname::text AS name, c.relkind::text AS relkind,
       obj_description(c.oid, 'pg_class') AS comment
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE {_PG_RELATIONS}
"""

# A domain is classified by its base type; enum labels are read through the domain too.
_PG_COLUMNS = f"""
SELECT n.nspname::text AS schema_name, c.relname::text AS table_name, a.attname::text AS name,
       a.attnum::int AS position,
       format_type(a.atttypid, a.atttypmod) AS data_type,
       CASE WHEN t.typtype = 'd' THEN format_type(t.typbasetype, t.typtypmod) END AS base_type,
       NOT a.attnotnull AS nullable,
       col_description(c.oid, a.attnum) AS comment,
       NOT a.attislocal AS inherited,
       ARRAY(SELECT e.enumlabel::text FROM pg_enum e
             WHERE e.enumtypid = CASE WHEN t.typtype = 'd' THEN t.typbasetype ELSE a.atttypid END
             ORDER BY e.enumsortorder) AS enum_values
FROM pg_attribute a
JOIN pg_class c ON c.oid = a.attrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_type t ON t.oid = a.atttypid
WHERE a.attnum > 0 AND NOT a.attisdropped AND {_PG_RELATIONS}
"""

# `enforced`: validated, and not declared NOT ENFORCED (a column newer servers have).
# Constraints cloned onto a partitioned reference (conparentid <> 0) are skipped.
_PG_CONSTRAINTS = f"""
SELECT n.nspname::text AS schema_name, c.relname::text AS table_name, con.conname::text AS name,
       con.contype::text AS contype,
       ARRAY(SELECT a.attname::text FROM unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum
             ORDER BY k.ord) AS columns,
       fn.nspname::text AS ref_schema, fc.relname::text AS ref_table,
       ARRAY(SELECT a.attname::text FROM unnest(con.confkey) WITH ORDINALITY AS k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = con.confrelid AND a.attnum = k.attnum
             ORDER BY k.ord) AS ref_columns,
       (con.convalidated AND COALESCE((to_jsonb(con) ->> 'conenforced')::boolean, true)) AS enforced
FROM pg_constraint con
JOIN pg_class c ON c.oid = con.conrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
LEFT JOIN pg_class fc ON fc.oid = con.confrelid
LEFT JOIN pg_namespace fn ON fn.oid = fc.relnamespace
WHERE con.contype IN ('p', 'u', 'f') AND con.conparentid = 0 AND {_PG_RELATIONS}
"""

# Unique indexes that back no constraint (what `CREATE UNIQUE INDEX` and some migration
# tools produce). Partial and expression indexes do not make a column set unique.
_PG_UNIQUE_INDEXES = f"""
SELECT n.nspname::text AS schema_name, c.relname::text AS table_name, ic.relname::text AS name,
       ARRAY(SELECT a.attname::text FROM unnest(i.indkey::int2[]) WITH ORDINALITY AS k(attnum, ord)
             JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum
             WHERE k.ord <= i.indnkeyatts ORDER BY k.ord) AS columns
FROM pg_index i
JOIN pg_class c ON c.oid = i.indrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_class ic ON ic.oid = i.indexrelid
WHERE i.indisunique AND NOT i.indisprimary AND i.indisvalid
  AND i.indpred IS NULL AND i.indexprs IS NULL
  AND NOT EXISTS (SELECT 1 FROM pg_constraint con WHERE con.conindid = i.indexrelid)
  AND {_PG_RELATIONS}
"""

_PG_INHERITS = """
SELECT cn.nspname::text AS schema_name, c.relname::text AS table_name,
       pn.nspname::text AS parent_schema, p.relname::text AS parent_table
FROM pg_inherits i
JOIN pg_class c ON c.oid = i.inhrelid
JOIN pg_namespace cn ON cn.oid = c.relnamespace
JOIN pg_class p ON p.oid = i.inhparent
JOIN pg_namespace pn ON pn.oid = p.relnamespace
WHERE NOT c.relispartition AND c.relkind IN ('r', 'p', 'f')
"""


def extract_postgres(conn: Any, *, schemas: Optional[Sequence[str]] = None,
                     captured_at: Optional[datetime] = None) -> dict:
    """The connection's current Postgres database (PostgreSQL 12 or later)."""
    database = _query(conn, "SELECT current_database()::text AS database_name")[0]["database_name"]
    tables = [{"schema_name": r["schema_name"], "name": r["name"], "comment": r["comment"],
               "kind": "view" if r["relkind"] in ("v", "m") else "table"}
              for r in _query(conn, _PG_TABLES)]
    columns = []
    for r in _query(conn, _PG_COLUMNS):
        values = list(r["enum_values"] or [])
        if values:
            type_class = "enum"
        else:  # a domain is classified by its base type
            type_class = classify_type(r["base_type"]) if r["base_type"] else None
        columns.append({**r, "enum_values": values or None, "type_class": type_class})
    keys, fks = [], []
    for r in _query(conn, _PG_CONSTRAINTS):
        if r["contype"] == "f":
            fks.append({**r, "columns": list(r["columns"]), "ref_columns": list(r["ref_columns"])})
        else:
            keys.append({**r, "columns": list(r["columns"]), "primary": r["contype"] == "p"})
    keys += [{**r, "columns": list(r["columns"]), "primary": False, "enforced": True}
             for r in _query(conn, _PG_UNIQUE_INDEXES)]
    return _assemble(engine="postgres", database=database, captured_at=captured_at, tables=tables,
                     columns=columns, keys=keys, foreign_keys=fks, inherits=_query(conn, _PG_INHERITS),
                     schemas=schemas)


# ---------------------------------------------------------------------- snowflake

_SF_BARE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_SF_TABLE_KINDS = {"BASE TABLE": "table", "EXTERNAL TABLE": "table", "VIEW": "view",
                   "MATERIALIZED VIEW": "view"}  # temporary and event tables are skipped
#: Snowflake documents a 10,000-row cap for several SHOW commands. Its page for SHOW
#: PRIMARY KEYS states none, and the other two commands used here are undocumented, so a
#: result this long is treated as possibly cut short.
_SF_SHOW_LIMIT = 10_000


def _sf_quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sf_ident(name: str) -> str:
    """A database name as Snowflake SQL: bare when that is safe (Snowflake then folds it
    to upper case, as it did when the database was created unquoted), otherwise quoted."""
    return name if _SF_BARE.match(name) else _sf_quoted(name)


def _yes(value: Any) -> bool:
    return str(value).strip().upper() in ("YES", "TRUE", "Y")


def _grouped(rows: List[dict], key: Sequence[str], column: str) -> Dict[tuple, List[str]]:
    """SHOW ... KEYS output has one row per key column; collect them in key order."""
    out: Dict[tuple, List[tuple]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in key)].append((int(r["key_sequence"]), r[column]))
    return {k: [name for _, name in sorted(v)] for k, v in out.items()}


def _show(conn: Any, what: str, scopes: Sequence[str], required: Sequence[str],
          notes: List[str]) -> Optional[List[dict]]:
    """Run `SHOW <what> IN <scope>` for each scope. None, with a note, if the command
    fails or its output lacks a column this code needs."""
    rows: List[dict] = []
    for scope in scopes:
        try:
            part = _query(conn, f"SHOW {what} IN {scope}")
        except Exception as exc:  # noqa: BLE001 - driver-specific error types
            notes.append(f"SHOW {what} failed ({type(exc).__name__}: {str(exc).splitlines()[0][:120]})")
            return None
        missing = [c for c in required if part and c not in part[0]]
        if missing:
            notes.append(f"SHOW {what} output has no column(s) {missing}")
            return None
        if len(part) >= _SF_SHOW_LIMIT:
            notes.append(f"SHOW {what} IN {scope} returned {len(part)} rows, which may be Snowflake's "
                         "limit for a SHOW command: some keys may be missing. Read one schema at a time.")
        rows += part
    return rows


def extract_snowflake(conn: Any, *, database: Optional[str] = None,
                      schemas: Optional[Sequence[str]] = None,
                      captured_at: Optional[datetime] = None) -> dict:
    """One Snowflake database: `database`, or the session's current one. Only objects the
    session's role can see are listed. See the module docstring: not run against a live
    account."""
    if database is None:
        database = _query(conn, "SELECT CURRENT_DATABASE() AS database_name")[0]["database_name"]
        if not database:
            raise ExtractError("the Snowflake session has no current database; pass `database`")
    scope = _sf_ident(database)
    info = f"{scope}.INFORMATION_SCHEMA"
    # With a schema list, every statement is narrowed to it: Snowflake refuses
    # INFORMATION_SCHEMA queries that are not selective enough.
    if schemas:
        literals = ", ".join("'" + s.replace("'", "''") + "'" for s in schemas)
        not_system = f"IN ({literals})"
        show_scopes = [f"SCHEMA {scope}.{_sf_quoted(s)}" for s in schemas]
    else:
        not_system = "<> 'INFORMATION_SCHEMA'"
        show_scopes = [f"DATABASE {scope}"]
    notes: List[str] = []

    table_rows = _query(conn, f"SELECT table_catalog, table_schema, table_name, table_type, comment "
                              f"FROM {info}.TABLES WHERE table_schema {not_system}")
    if table_rows:
        database = table_rows[0]["table_catalog"]  # the stored spelling
    tables = [{"schema_name": r["table_schema"], "name": r["table_name"], "comment": r["comment"],
               "kind": _SF_TABLE_KINDS[r["table_type"]]}
              for r in table_rows if r["table_type"] in _SF_TABLE_KINDS]
    columns = [{"schema_name": r["table_schema"], "table_name": r["table_name"], "name": r["column_name"],
                "position": int(r["ordinal_position"]), "data_type": r["data_type"],
                "nullable": _yes(r["is_nullable"]), "comment": r["comment"]}
               for r in _query(conn, f"SELECT table_schema, table_name, column_name, ordinal_position, "
                                     f"data_type, is_nullable, comment FROM {info}.COLUMNS "
                                     f"WHERE table_schema {not_system}")]

    # Constraint-level facts (documented): which exist, and whether each is enforced.
    constraints = _query(conn, f"SELECT constraint_schema, constraint_name, table_schema, table_name, "
                               f"constraint_type, enforced, rely FROM {info}.TABLE_CONSTRAINTS "
                               f"WHERE constraint_schema {not_system}")
    facts = {(c["table_schema"], c["table_name"], c["constraint_name"]): c for c in constraints}

    def fact(schema: str, table: str, name: str) -> dict:
        c = facts.get((schema, table, name))
        return {"enforced": _yes(c["enforced"]) if c else False, "rely": _yes(c["rely"]) if c else None}

    keys: List[dict] = []
    key_cols = ("schema_name", "table_name", "column_name", "key_sequence", "constraint_name")
    pk_rows = _show(conn, "PRIMARY KEYS", show_scopes, key_cols, notes)
    uq_rows = _show(conn, "UNIQUE KEYS", show_scopes, key_cols, notes)
    for rows, primary in ((pk_rows, True), (uq_rows, False)):
        if rows is None:
            notes.append(f"{'primary' if primary else 'unique'} keys are missing from this snapshot")
            continue
        for (schema, table, name), cols in _grouped(
                rows, ("schema_name", "table_name", "constraint_name"), "column_name").items():
            keys.append({"schema_name": schema, "table_name": table, "name": name, "columns": cols,
                         "primary": primary, **fact(schema, table, name)})

    fks: List[dict] = []
    fk_cols = ("pk_database_name", "pk_schema_name", "pk_table_name", "pk_column_name",
               "fk_schema_name", "fk_table_name", "fk_column_name", "key_sequence", "fk_name")
    fk_rows = _show(conn, "IMPORTED KEYS", show_scopes, fk_cols, notes)
    if fk_rows is not None:
        group = ("fk_schema_name", "fk_table_name", "fk_name", "pk_database_name", "pk_schema_name",
                 "pk_table_name")
        referenced = _grouped(fk_rows, group, "pk_column_name")
        for g, cols in _grouped(fk_rows, group, "fk_column_name").items():
            schema, table, name, ref_db, ref_schema, ref_table = g
            fks.append({"schema_name": schema, "table_name": table, "name": name, "columns": cols,
                        "ref_database": ref_db, "ref_schema": ref_schema, "ref_table": ref_table,
                        "ref_columns": referenced[g], **fact(schema, table, name)})
    else:
        # Documented fallback: which table references which, without the columns.
        notes.append("foreign keys are recorded between tables, without their columns")
        by_name = {(c["constraint_schema"], c["constraint_name"]): c for c in constraints}
        for r in _query(conn, f"SELECT constraint_schema, constraint_name, unique_constraint_schema, "
                              f"unique_constraint_name FROM {info}.REFERENTIAL_CONSTRAINTS "
                              f"WHERE constraint_schema {not_system}"):
            own = by_name.get((r["constraint_schema"], r["constraint_name"]))
            target = by_name.get((r["unique_constraint_schema"], r["unique_constraint_name"]))
            if own is None or target is None:
                notes.append(f"foreign key {r['constraint_name']} could not be resolved to two tables")
                continue
            fks.append({"schema_name": own["table_schema"], "table_name": own["table_name"],
                        "name": own["constraint_name"], "columns": [], "ref_columns": [],
                        "ref_schema": target["table_schema"], "ref_table": target["table_name"],
                        "enforced": _yes(own["enforced"]), "rely": _yes(own["rely"])})

    return _assemble(engine="snowflake", database=database, captured_at=captured_at, tables=tables,
                     columns=columns, keys=keys, foreign_keys=fks, schemas=schemas, notes=notes)


EXTRACTORS = {"duckdb": extract_duckdb, "postgres": extract_postgres, "snowflake": extract_snowflake}


# ------------------------------------------------------------------------ dry run

CURRENT_DATABASE_PLACEHOLDER = "<current database>"


class _Recorder:
    """A stand-in connection that records statements and returns no rows."""

    def __init__(self, fail: Sequence[str] = ()):
        self.statements: List[str] = []
        self.fail = fail
        self.description: list = []
        self._rows: list = []

    def cursor(self) -> "_Recorder":
        return self

    def execute(self, sql: str) -> None:
        self.statements.append(sql)
        if any(text in sql for text in self.fail):
            raise RuntimeError("dry run")
        asks_database = sql.lower().startswith("select current_database()")
        self.description = [("database_name",)] if asks_database else []
        self._rows = [(CURRENT_DATABASE_PLACEHOLDER,)] if asks_database else []

    def fetchall(self) -> list:
        return self._rows

    def close(self) -> None:
        pass


def planned_statements(engine: str, **options: Any) -> List[str]:
    """Every statement an extractor can send, in order, without connecting to anything.
    For Snowflake this includes the one statement used only when `SHOW IMPORTED KEYS` is
    unavailable. Where the database is read from the session, its name appears as
    `<current database>`."""
    runs = [_Recorder()] + ([_Recorder(fail=["SHOW IMPORTED KEYS"])] if engine == "snowflake" else [])
    seen: List[str] = []
    for recorder in runs:
        try:
            EXTRACTORS[engine](recorder, **options)
        except ExtractError:
            pass  # a schema filter finds no tables in a run that returns no rows
        seen += [s for s in recorder.statements if s not in seen]
    return [" ".join(s.split()) for s in seen]


def dry_run_text(engine: str, **options: Any) -> str:
    statements = planned_statements(engine, **options)
    lines = [f"-- {len(statements)} statements for {engine}; nothing was connected to or run."]
    if engine == "snowflake":
        lines.append("-- The REFERENTIAL_CONSTRAINTS statement runs only if SHOW IMPORTED KEYS is unavailable.")
    return "\n".join(lines + [f"{s};" for s in statements])


# --------------------------------------------------------------------- connecting


def connect(engine: str, *, dsn_env: Optional[str] = None, connection: Optional[str] = None,
            path: Optional[Path] = None) -> Any:
    """Open a read-only connection. Credentials never pass through this program's
    arguments or files:

    - **Snowflake**: a named entry in the connector's own `connections.toml`, or its
      default connection. Use a role that has only the privileges you want read.
    - **Postgres**: libpq's own sources (`PGHOST`, `PGDATABASE`, `PGSERVICE`,
      `~/.pgpass`, ...), or a connection string held in the environment variable named
      by `dsn_env`. The session is set read-only.
    - **DuckDB**: a database file, opened read-only.
    """
    if engine == "duckdb":
        if path is None:
            raise ConnectError("duckdb needs --path to a database file")
        if not Path(path).exists():
            raise ConnectError(f"no DuckDB file at {path}")
        try:
            import duckdb
        except ImportError:
            raise ConnectError("DuckDB needs its driver: pip install duckdb") from None
        return duckdb.connect(str(path), read_only=True)
    if engine == "postgres":
        try:
            import psycopg
        except ImportError:
            raise ConnectError('Postgres needs its driver: pip install "psycopg[binary]" '
                               "(inside the ontokit project: uv sync --extra postgres)") from None
        if dsn_env is not None and not os.environ.get(dsn_env):
            raise ConnectError(f"environment variable {dsn_env} is not set")
        try:
            conn = psycopg.connect(os.environ[dsn_env] if dsn_env else "")
        except Exception as exc:  # noqa: BLE001 - the driver raises its own types
            source = f"the connection string in {dsn_env}" if dsn_env else "libpq's settings (PGHOST, PGDATABASE, ...)"
            raise ConnectError(f"could not connect to Postgres using {source}: {str(exc).strip()}") from None
        conn.read_only = True
        return conn
    if engine == "snowflake":
        try:
            import snowflake.connector
        except ImportError:
            raise ConnectError("Snowflake needs its driver: pip install snowflake-connector-python "
                               "(inside the ontokit project: uv sync --extra snowflake)") from None
        try:
            with warnings.catch_warnings():
                # The connector warns about a future default of its own on every connect.
                warnings.filterwarnings("ignore", category=FutureWarning, module=r"snowflake\.")
                return snowflake.connector.connect(**({"connection_name": connection} if connection else {}))
        except Exception as exc:  # noqa: BLE001 - the connector raises its own types
            which = f"the connection named {connection!r}" if connection else "a default connection"
            raise ConnectError(
                f"could not open {which}: {str(exc).strip()}\n"
                "Connections are defined in the Snowflake connector's own connections.toml "
                "(usually ~/.snowflake/connections.toml); see SNOWFLAKE-SNAPSHOT.md.") from None
    raise ConnectError(f"unknown engine {engine!r} (choose from {', '.join(ENGINES)})")


# ------------------------------------------------------------------- command line


def summary(snapshot: dict) -> str:
    """One line: what the snapshot holds."""
    tables = snapshot["tables"]
    count = {kind: sum(t["kind"] == kind for t in tables) for kind in ("table", "view")}
    keyed = sum(bool(t["primary_key"]) for t in tables)
    fks = [fk for t in tables for fk in t["foreign_keys"]]
    return (f"{snapshot['engine']} {snapshot['database']}: {count['table']} tables "
            f"({keyed} with a primary key), {count['view']} views, {len(fks)} foreign keys "
            f"({sum(fk['enforced'] for fk in fks)} enforced)")


def read_catalog(engine: str, *, schemas: Optional[Sequence[str]] = None, database: Optional[str] = None,
                 dsn_env: Optional[str] = None, connection: Optional[str] = None,
                 path: Optional[Path] = None) -> dict:
    """Connect, read the catalog, disconnect. Returns the snapshot as plain data."""
    if engine not in EXTRACTORS:
        raise ConnectError(f"unknown engine {engine!r} (choose from {', '.join(ENGINES)})")
    options = extract_options(engine, schemas=schemas, database=database)
    conn = connect(engine, dsn_env=dsn_env, connection=connection, path=path)
    try:
        return EXTRACTORS[engine](conn, **options)
    finally:
        conn.close()


def extract_options(engine: str, *, schemas: Optional[Sequence[str]], database: Optional[str]) -> dict:
    options: Dict[str, Any] = {"schemas": list(schemas) if schemas else None}
    if database is not None:
        if engine != "snowflake":
            raise ConnectError("--database applies to Snowflake; other engines read the database "
                               "they connect to")
        options["database"] = database
    return options


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="catalog_reader.py",
        description="Read a database catalog (names, types, keys, comments) into a JSON snapshot. "
                    "Catalog queries only: no table's rows are read. Credentials are never arguments.")
    parser.add_argument("--engine", required=True, choices=ENGINES)
    parser.add_argument("-o", "--output", type=Path, help="snapshot file to write (JSON)")
    parser.add_argument("--schema", action="append", metavar="NAME",
                        help="schema to include, exact case; repeatable (default: all)")
    parser.add_argument("--database", help="Snowflake: database to read (default: the session's)")
    parser.add_argument("--connection", metavar="NAME",
                        help="Snowflake: connection name in connections.toml (default: the default connection)")
    parser.add_argument("--dsn-env", metavar="VAR",
                        help="Postgres: environment variable holding the connection string "
                             "(default: libpq's PG* variables)")
    parser.add_argument("--path", type=Path, help="DuckDB: database file")
    parser.add_argument("--dry-run", action="store_true",
                        help="print every statement that would be sent, connect to nothing, and stop")
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            print(dry_run_text(args.engine, **extract_options(args.engine, schemas=args.schema,
                                                              database=args.database)))
            return 0
        if args.output is None:
            raise ConnectError("give the snapshot file to write with -o (or use --dry-run)")
        snapshot = read_catalog(args.engine, schemas=args.schema, database=args.database,
                                dsn_env=args.dsn_env, connection=args.connection, path=args.path)
    except (ConnectError, ExtractError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - driver errors differ; show them as messages
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.output}: {summary(snapshot)}")
    for note in snapshot["notes"]:
        print(f"  note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

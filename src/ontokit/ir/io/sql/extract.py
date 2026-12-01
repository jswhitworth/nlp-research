"""Read a database catalog into a `SchemaSnapshot`. Read-only: every statement is a
catalog `SELECT` or `SHOW`, and no table's rows are ever queried.

Each extractor takes an open DB-API connection (anything with `cursor()`, `execute`,
`description` and `fetchall`), so the caller owns drivers, credentials and sessions.
`connect.py` opens one for the CLI.

What was verified, and how:

- **DuckDB**: run in the tests against an in-memory database.
- **Postgres**: reads `pg_catalog`, not `information_schema`, because the latter hides
  constraints on tables the role does not own, which is the usual case for a read-only
  role. Run against a local PostgreSQL 14 in `tests/ontokit/test_sql_postgres.py`.
  `conenforced` exists only in newer servers and is read through `to_jsonb`, so the
  query also runs where the column is absent.
- **Snowflake**: *not run against a live account.* The statements follow Snowflake's
  documentation for `INFORMATION_SCHEMA.TABLES`, `COLUMNS`, `TABLE_CONSTRAINTS`,
  `REFERENTIAL_CONSTRAINTS` and `SHOW PRIMARY KEYS`. Snowflake documents no tabular
  source for the *columns* of foreign and unique keys; `SHOW IMPORTED KEYS` and
  `SHOW UNIQUE KEYS` provide them but are undocumented, so their output is matched by
  column name and, if either is unavailable, the snapshot records foreign keys between
  tables without columns and says so in `notes`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from typing import Any

from .... import __version__
from .snapshot import (Column, Engine, ForeignKey, Key, SchemaSnapshot, Table, TableRef,
                       classify_type)


class ExtractError(RuntimeError):
    pass


def _query(conn: Any, sql: str) -> list[dict[str, Any]]:
    """Run one statement and return rows as dicts keyed by lower-cased column name."""
    cur = conn.cursor()
    try:
        cur.execute(sql)
        names = [d[0].lower() for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]
    finally:
        cur.close()


def _assemble(*, engine: Engine, database: str, captured_at: datetime | None,
              tables: Iterable[dict], columns: Iterable[dict], keys: Iterable[dict],
              foreign_keys: Iterable[dict], inherits: Iterable[dict] = (),
              schemas: Sequence[str] | None = None, notes: Sequence[str] = ()) -> SchemaSnapshot:
    """Build a snapshot from flat rows. Output order is fixed (tables by schema and name,
    columns by position, keys by their columns), so the same catalog gives the same hash
    apart from `captured_at`."""
    wanted = set(schemas) if schemas else None
    kept = {(t["schema_name"], t["name"]): t for t in tables
            if wanted is None or t["schema_name"] in wanted}
    if wanted is not None:
        missing = sorted(wanted - {s for s, _ in kept})
        if missing:
            raise ExtractError(f"no tables found in schema(s) {missing} of {database!r} "
                               "(names are case-sensitive)")

    cols: dict[tuple, list[dict]] = defaultdict(list)
    for c in columns:
        cols[(c["schema_name"], c["table_name"])].append(c)
    pks: dict[tuple, Key] = {}
    uniques: dict[tuple, dict[tuple, Key]] = defaultdict(dict)
    for k in keys:
        ref = (k["schema_name"], k["table_name"])
        key = Key(name=k.get("name"), columns=list(k["columns"]), enforced=bool(k["enforced"]),
                  rely=k.get("rely"))
        if k["primary"]:
            pks[ref] = key
        else:
            uniques[ref].setdefault(tuple(sorted(key.columns)), key)
    fks: dict[tuple, list[ForeignKey]] = defaultdict(list)
    for f in foreign_keys:
        ref_db = f.get("ref_database")
        fks[(f["schema_name"], f["table_name"])].append(ForeignKey(
            name=f.get("name"), columns=list(f["columns"]),
            ref_database=None if ref_db in (None, database) else ref_db,
            ref_schema=f["ref_schema"], ref_table=f["ref_table"],
            ref_columns=list(f["ref_columns"]), enforced=bool(f["enforced"]), rely=f.get("rely")))
    parents: dict[tuple, list[TableRef]] = defaultdict(list)
    for i in inherits:
        parents[(i["schema_name"], i["table_name"])].append(
            TableRef(schema_name=i["parent_schema"], name=i["parent_table"]))

    out = []
    for ref, t in sorted(kept.items()):
        pk = pks.get(ref)
        pk_cols = tuple(sorted(pk.columns)) if pk else None
        out.append(Table(
            schema_name=ref[0], name=ref[1], kind=t["kind"], comment=t.get("comment") or None,
            columns=[Column(name=c["name"], position=i, data_type=str(c["data_type"]),
                            type_class=c.get("type_class"), nullable=bool(c["nullable"]),
                            comment=c.get("comment") or None, enum_values=c.get("enum_values") or None,
                            inherited=bool(c.get("inherited", False)))
                     for i, c in enumerate(sorted(cols.get(ref, ()), key=lambda c: c["position"]), start=1)],
            primary_key=pk,
            unique_keys=[k for cols_, k in sorted(uniques.get(ref, {}).items()) if cols_ != pk_cols],
            foreign_keys=sorted(fks.get(ref, ()), key=lambda f: (f.columns, f.name or "")),
            inherits=sorted(parents.get(ref, ()), key=lambda p: (p.schema_name, p.name)),
        ))
    return SchemaSnapshot(engine=engine, database=database,
                          captured_at=captured_at or datetime.now(timezone.utc).replace(microsecond=0),
                          extractor=f"ontokit {__version__}", notes=list(notes), tables=out)


# ------------------------------------------------------------------------- duckdb


def _duckdb_enum_values(data_type: str) -> list[str] | None:
    if not data_type.upper().startswith("ENUM("):
        return None
    return [v.replace("''", "'") for v in re.findall(r"'((?:[^']|'')*)'", data_type)]


def extract_duckdb(conn: Any, *, schemas: Sequence[str] | None = None,
                   captured_at: datetime | None = None) -> SchemaSnapshot:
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


def extract_postgres(conn: Any, *, schemas: Sequence[str] | None = None,
                     captured_at: datetime | None = None) -> SchemaSnapshot:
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


def _sf_ident(name: str) -> str:
    """A database name as Snowflake SQL: bare when that is safe (Snowflake then folds it
    to upper case, as it did when the database was created unquoted), otherwise quoted."""
    return name if _SF_BARE.match(name) else '"' + name.replace('"', '""') + '"'


def _yes(value: Any) -> bool:
    return str(value).strip().upper() in ("YES", "TRUE", "Y")


def _grouped(rows: list[dict], key: Sequence[str], column: str) -> dict[tuple, list[str]]:
    """SHOW ... KEYS output has one row per key column; collect them in key order."""
    out: dict[tuple, list[tuple]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in key)].append((int(r["key_sequence"]), r[column]))
    return {k: [name for _, name in sorted(v)] for k, v in out.items()}


#: Snowflake documents a 10,000-row cap for several SHOW commands. Its page for SHOW
#: PRIMARY KEYS states none, and the other two commands used here are undocumented, so a
#: result this long is treated as possibly cut short.
_SF_SHOW_LIMIT = 10_000


def _sf_quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _show(conn: Any, what: str, scopes: Sequence[str], required: Sequence[str],
          notes: list[str]) -> list[dict] | None:
    """Run `SHOW <what> IN <scope>` for each scope. None, with a note, if the command
    fails or its output lacks a column this code needs."""
    rows: list[dict] = []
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


def extract_snowflake(conn: Any, *, database: str | None = None, schemas: Sequence[str] | None = None,
                      captured_at: datetime | None = None) -> SchemaSnapshot:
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
    # INFORMATION_SCHEMA queries that return too much, and caps SHOW output.
    if schemas:
        literals = ", ".join("'" + s.replace("'", "''") + "'" for s in schemas)
        not_system = f"IN ({literals})"
        show_scopes = [f"SCHEMA {scope}.{_sf_quoted(s)}" for s in schemas]
    else:
        not_system = "<> 'INFORMATION_SCHEMA'"
        show_scopes = [f"DATABASE {scope}"]
    notes: list[str] = []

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

    keys: list[dict] = []
    pk_rows = _show(conn, "PRIMARY KEYS", show_scopes,
                    ("schema_name", "table_name", "column_name", "key_sequence", "constraint_name"), notes)
    uq_rows = _show(conn, "UNIQUE KEYS", show_scopes,
                    ("schema_name", "table_name", "column_name", "key_sequence", "constraint_name"), notes)
    for rows, primary in ((pk_rows, True), (uq_rows, False)):
        if rows is None:
            notes.append(f"{'primary' if primary else 'unique'} keys are missing from this snapshot")
            continue
        for (schema, table, name), cols in _grouped(
                rows, ("schema_name", "table_name", "constraint_name"), "column_name").items():
            keys.append({"schema_name": schema, "table_name": table, "name": name, "columns": cols,
                         "primary": primary, **fact(schema, table, name)})

    fks: list[dict] = []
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
        self.statements: list[str] = []
        self.fail = fail

    def cursor(self) -> "_Recorder":
        return self

    def execute(self, sql: str) -> None:
        self.statements.append(sql)
        if any(text in sql for text in self.fail):
            raise RuntimeError("dry run")
        asks_database = sql.lower().startswith("select current_database()")
        self.description = [("database_name",)] if asks_database else []
        self._rows = [(CURRENT_DATABASE_PLACEHOLDER,)] if asks_database else []

    def fetchall(self) -> list[tuple]:
        return self._rows

    def close(self) -> None:
        pass


def planned_statements(engine: str, **options: Any) -> list[str]:
    """Every statement an extractor can send, in order, without connecting to anything.
    For Snowflake this includes the one statement used only when `SHOW IMPORTED KEYS` is
    unavailable. Where the database is read from the session, its name appears as
    `<current database>`."""
    runs = [_Recorder()] + ([_Recorder(fail=["SHOW IMPORTED KEYS"])] if engine == "snowflake" else [])
    seen: list[str] = []
    for recorder in runs:
        try:
            EXTRACTORS[engine](recorder, **options)
        except ExtractError:
            pass  # a schema filter finds no tables in a run that returns no rows
        seen += [s for s in recorder.statements if s not in seen]
    return [" ".join(s.split()) for s in seen]

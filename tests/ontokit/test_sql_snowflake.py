"""The Snowflake extractor, against canned catalog rows.

There is no Snowflake account in the test environment, so this checks only how rows are
turned into a snapshot, not that the statements run. The canned shapes follow Snowflake's
documentation for INFORMATION_SCHEMA and SHOW PRIMARY KEYS; the shapes of SHOW UNIQUE
KEYS and SHOW IMPORTED KEYS are undocumented and assumed.
"""

from okhelpers import T0

from ontokit.ir.io.sql import extract_snowflake, import_snapshot


class FakeCursor:
    def __init__(self, conn):
        self.conn, self.description, self._rows = conn, None, []

    def execute(self, sql):
        self.conn.statements.append(sql)
        for needle, result in self.conn.routes:
            if needle in sql:
                if isinstance(result, Exception):
                    raise result
                columns, rows = result
                self.description = [(c,) for c in columns]
                self._rows = rows
                return
        raise AssertionError(f"unexpected statement: {sql}")

    def fetchall(self):
        return self._rows

    def close(self):
        pass


class FakeSnowflake:
    """Answers each statement by the first route whose text it contains."""

    def __init__(self, routes):
        self.routes, self.statements = routes, []

    def cursor(self):
        return FakeCursor(self)


KEY_COLS = ["created_on", "database_name", "schema_name", "table_name", "column_name", "key_sequence",
            "constraint_name", "rely", "comment"]
FK_COLS = ["created_on", "pk_database_name", "pk_schema_name", "pk_table_name", "pk_column_name",
           "fk_database_name", "fk_schema_name", "fk_table_name", "fk_column_name", "key_sequence",
           "update_rule", "delete_rule", "fk_name", "pk_name", "deferrability", "rely", "comment"]


def key_row(table, column, seq, name):
    return (None, "ANALYTICS", "PUBLIC", table, column, seq, name, "false", None)


def fk_row(pk_table, pk_col, fk_table, fk_col, seq, name, pk_db="ANALYTICS"):
    return (None, pk_db, "PUBLIC", pk_table, pk_col, "ANALYTICS", "PUBLIC", fk_table, fk_col, seq,
            "NO ACTION", "NO ACTION", name, "PK", "NOT DEFERRABLE", "false", None)


def routes(*, imported_keys=None, unique_keys=None):
    tables = [("ANALYTICS", "PUBLIC", name, kind, comment) for name, kind, comment in [
        ("CUSTOMERS", "BASE TABLE", "One row per customer"), ("ORDERS", "BASE TABLE", None),
        ("ORDER_LINES", "BASE TABLE", None), ("LEDGER", "BASE TABLE", None),
        ("V_ACTIVE", "VIEW", None), ("SCRATCH", "TEMPORARY TABLE", None), ("EVENTS", "EVENT TABLE", None)]]
    columns = [("PUBLIC", t, c, pos, dtype, nullable, comment) for t, c, pos, dtype, nullable, comment in [
        ("CUSTOMERS", "ID", 1, "NUMBER", "NO", None), ("CUSTOMERS", "EMAIL", 2, "TEXT", "YES", "Login email"),
        ("CUSTOMERS", "IS_ACTIVE", 3, "BOOLEAN", "YES", None),
        ("ORDERS", "ID", 1, "NUMBER", "NO", None), ("ORDERS", "CUSTOMER_ID", 2, "NUMBER", "YES", None),
        ("ORDERS", "PLACED_AT", 3, "TIMESTAMP_NTZ", "YES", None), ("ORDERS", "REGION_ID", 4, "NUMBER", "YES", None),
        ("ORDER_LINES", "ORDER_ID", 2, "NUMBER", "NO", None), ("ORDER_LINES", "LINE_NO", 1, "NUMBER", "NO", None),
        ("ORDER_LINES", "AMOUNT", 3, "NUMBER", "YES", None),
        ("LEDGER", "ID", 1, "NUMBER", "NO", None), ("LEDGER", "ORDER_ID", 2, "NUMBER", "NO", None),
        ("V_ACTIVE", "ID", 1, "NUMBER", "YES", None), ("SCRATCH", "X", 1, "NUMBER", "YES", None)]]
    constraints = [("PUBLIC", name, "PUBLIC", table, kind, enforced, rely) for name, table, kind, enforced, rely in [
        ("PK_CUSTOMERS", "CUSTOMERS", "PRIMARY KEY", "NO", "NO"), ("UQ_EMAIL", "CUSTOMERS", "UNIQUE", "NO", "NO"),
        ("PK_ORDERS", "ORDERS", "PRIMARY KEY", "NO", "NO"), ("FK_ORDER_CUSTOMER", "ORDERS", "FOREIGN KEY", "NO", "YES"),
        ("FK_ORDER_REGION", "ORDERS", "FOREIGN KEY", "NO", "NO"),
        ("PK_LINES", "ORDER_LINES", "PRIMARY KEY", "NO", "NO"), ("FK_LINE_ORDER", "ORDER_LINES", "FOREIGN KEY", "NO", "NO"),
        # A hybrid table: Snowflake enforces its keys.
        ("PK_LEDGER", "LEDGER", "PRIMARY KEY", "YES", "NO"), ("FK_LEDGER_ORDER", "LEDGER", "FOREIGN KEY", "YES", "NO")]]
    primary = [key_row("CUSTOMERS", "ID", 1, "PK_CUSTOMERS"), key_row("ORDERS", "ID", 1, "PK_ORDERS"),
               key_row("ORDER_LINES", "LINE_NO", 2, "PK_LINES"), key_row("ORDER_LINES", "ORDER_ID", 1, "PK_LINES"),
               key_row("LEDGER", "ID", 1, "PK_LEDGER")]
    if unique_keys is None:
        unique_keys = (KEY_COLS, [key_row("CUSTOMERS", "EMAIL", 1, "UQ_EMAIL")])
    if imported_keys is None:
        imported_keys = (FK_COLS, [
            fk_row("CUSTOMERS", "ID", "ORDERS", "CUSTOMER_ID", 1, "FK_ORDER_CUSTOMER"),
            fk_row("REGIONS", "ID", "ORDERS", "REGION_ID", 1, "FK_ORDER_REGION", pk_db="REFERENCE"),
            fk_row("ORDERS", "ID", "ORDER_LINES", "ORDER_ID", 1, "FK_LINE_ORDER"),
            fk_row("ORDERS", "ID", "LEDGER", "ORDER_ID", 1, "FK_LEDGER_ORDER")])
    referential = [("PUBLIC", "FK_ORDER_CUSTOMER", "PUBLIC", "PK_CUSTOMERS"), ("PUBLIC", "FK_LINE_ORDER", "PUBLIC", "PK_ORDERS"),
                   ("PUBLIC", "FK_LEDGER_ORDER", "PUBLIC", "PK_ORDERS"), ("PUBLIC", "FK_ORDER_REGION", "REF", "PK_REGIONS")]
    return [
        ("CURRENT_DATABASE()", (["DATABASE_NAME"], [("ANALYTICS",)])),
        ("INFORMATION_SCHEMA.TABLES", (["TABLE_CATALOG", "TABLE_SCHEMA", "TABLE_NAME", "TABLE_TYPE", "COMMENT"], tables)),
        ("INFORMATION_SCHEMA.COLUMNS", (["TABLE_SCHEMA", "TABLE_NAME", "COLUMN_NAME", "ORDINAL_POSITION", "DATA_TYPE",
                                         "IS_NULLABLE", "COMMENT"], columns)),
        ("INFORMATION_SCHEMA.TABLE_CONSTRAINTS", (["CONSTRAINT_SCHEMA", "CONSTRAINT_NAME", "TABLE_SCHEMA", "TABLE_NAME",
                                                   "CONSTRAINT_TYPE", "ENFORCED", "RELY"], constraints)),
        ("INFORMATION_SCHEMA.REFERENTIAL_CONSTRAINTS", (["CONSTRAINT_SCHEMA", "CONSTRAINT_NAME", "UNIQUE_CONSTRAINT_SCHEMA",
                                                         "UNIQUE_CONSTRAINT_NAME"], referential)),
        ("SHOW PRIMARY KEYS", (KEY_COLS, primary)),
        ("SHOW UNIQUE KEYS", unique_keys),
        ("SHOW IMPORTED KEYS", imported_keys),
    ]


def test_snowflake_rows_become_a_snapshot():
    conn = FakeSnowflake(routes())
    snap = extract_snowflake(conn, captured_at=T0)
    assert (snap.engine, snap.database, snap.notes) == ("snowflake", "ANALYTICS", [])
    tables = {t.name: t for t in snap.tables}
    assert set(tables) == {"CUSTOMERS", "ORDERS", "ORDER_LINES", "LEDGER", "V_ACTIVE"}  # no temporary or event tables
    assert tables["V_ACTIVE"].kind == "view" and tables["CUSTOMERS"].comment == "One row per customer"
    assert [(c.name, c.type_class, c.nullable) for c in tables["CUSTOMERS"].columns] == [
        ("ID", "number", False), ("EMAIL", "text", True), ("IS_ACTIVE", "boolean", True)]
    assert [c.name for c in tables["ORDER_LINES"].columns] == ["LINE_NO", "ORDER_ID", "AMOUNT"]  # by position
    assert tables["ORDER_LINES"].primary_key.columns == ["ORDER_ID", "LINE_NO"]  # by key sequence
    assert [k.columns for k in tables["CUSTOMERS"].unique_keys] == [["EMAIL"]]

    # Standard tables: declared, not enforced. The hybrid table's keys are enforced.
    assert not tables["ORDERS"].primary_key.enforced and tables["LEDGER"].primary_key.enforced
    fks = {fk.name: fk for t in tables.values() for fk in t.foreign_keys}
    assert (fks["FK_ORDER_CUSTOMER"].enforced, fks["FK_ORDER_CUSTOMER"].rely) == (False, True)
    assert (fks["FK_LEDGER_ORDER"].enforced, fks["FK_LEDGER_ORDER"].rely) == (True, False)
    assert (fks["FK_ORDER_CUSTOMER"].columns, fks["FK_ORDER_CUSTOMER"].ref_columns) == (["CUSTOMER_ID"], ["ID"])
    assert fks["FK_ORDER_CUSTOMER"].ref_database is None and fks["FK_ORDER_REGION"].ref_database == "REFERENCE"

    # Every statement reads the catalog; none reads a table.
    assert all("INFORMATION_SCHEMA" in s or s.startswith(("SHOW ", "SELECT CURRENT_DATABASE()"))
               for s in conn.statements)
    assert "SHOW IMPORTED KEYS IN DATABASE ANALYTICS" in conn.statements


def test_snowflake_import_marks_unenforced_references():
    g, report = import_snapshot(extract_snowflake(FakeSnowflake(routes()), captured_at=T0))
    assert g.name == "sql-snowflake-analytics"
    assert (report["entities"], report["references"], report["unenforced_references"]) == (4, 3, 2)
    assert report["dangling_foreign_keys"] == ["PUBLIC.ORDERS(REGION_ID) -> REFERENCE.PUBLIC.REGIONS"]
    orders = g.resolve("snowflake:ANALYTICS.PUBLIC.ORDERS")
    assert orders.labels[0].text == "orders"
    assert g.resolve("snowflake:ANALYTICS.PUBLIC.ORDER_LINES").labels[0].text == "order lines"
    assert g.resolve("snowflake:ANALYTICS.PUBLIC.ORDERS.REGION_ID")  # its target is elsewhere: stays an attribute
    enforced = {}
    for r in g.relations.values():
        if r.kind == "references":
            (ev,) = g.evidence_for(r.id)
            enforced[(g.concepts[r.sources[0]].labels[0].text, r.predicate)] = (ev.value, ev.secondary.get("rely"))
    assert enforced == {("orders", "CUSTOMER_ID"): (0.0, 1.0), ("order lines", "ORDER_ID"): (0.0, 0.0),
                        ("ledger", "ORDER_ID"): (1.0, 0.0)}


def test_snowflake_database_argument_is_quoted_only_when_needed():
    conn = FakeSnowflake(routes())
    extract_snowflake(conn, database="analytics", captured_at=T0)
    assert not any("CURRENT_DATABASE" in s for s in conn.statements)
    assert any("FROM analytics.INFORMATION_SCHEMA.TABLES" in s for s in conn.statements)
    conn = FakeSnowflake(routes())
    snap = extract_snowflake(conn, database='my "odd" db', captured_at=T0)
    assert any('FROM "my ""odd"" db".INFORMATION_SCHEMA.TABLES' in s for s in conn.statements)
    assert snap.database == "ANALYTICS"  # the catalog's own spelling


def test_snowflake_falls_back_when_the_undocumented_commands_are_unavailable():
    conn = FakeSnowflake(routes(imported_keys=RuntimeError("SQL compilation error: unsupported"),
                                unique_keys=(["created_on", "something_else"], [(None, 1)])))
    snap = extract_snowflake(conn, captured_at=T0)
    assert any("SHOW IMPORTED KEYS failed" in n for n in snap.notes)
    assert any("SHOW UNIQUE KEYS output has no column" in n for n in snap.notes)
    assert "foreign keys are recorded between tables, without their columns" in snap.notes
    assert any("FK_ORDER_REGION could not be resolved" in n for n in snap.notes)
    tables = {t.name: t for t in snap.tables}
    assert tables["CUSTOMERS"].unique_keys == [] and tables["CUSTOMERS"].primary_key.columns == ["ID"]
    (fk,) = tables["ORDERS"].foreign_keys
    assert (fk.name, fk.columns, fk.ref_table, fk.enforced, fk.rely) == ("FK_ORDER_CUSTOMER", [], "CUSTOMERS", False, True)

    g, report = import_snapshot(snap)
    assert report["references"] == 3 and report["notes"] == snap.notes
    ref = next(r for r in g.relations.values() if r.predicate == "FK_ORDER_CUSTOMER")
    assert ref.kind == "references" and ref.cardinality is None and ref.optional is None
    assert g.resolve("snowflake:ANALYTICS.PUBLIC.ORDERS.CUSTOMER_ID")  # column unknown to the key: kept


def test_snowflake_schema_list_narrows_every_statement():
    conn = FakeSnowflake(routes())
    snap = extract_snowflake(conn, schemas=["PUBLIC"], captured_at=T0)
    assert len(snap.tables) == 5
    assert 'SHOW IMPORTED KEYS IN SCHEMA ANALYTICS."PUBLIC"' in conn.statements
    assert not any("IN DATABASE" in s for s in conn.statements)
    assert all("IN ('PUBLIC')" in s for s in conn.statements if "INFORMATION_SCHEMA" in s)


def test_snowflake_notes_a_truncated_show(monkeypatch):
    from ontokit.ir.io.sql import catalog_reader

    monkeypatch.setattr(catalog_reader, "_SF_SHOW_LIMIT", 5)  # the canned primary keys have 5 rows
    snap = extract_snowflake(FakeSnowflake(routes()), captured_at=T0)
    assert any("SHOW PRIMARY KEYS IN DATABASE ANALYTICS returned 5 rows" in n for n in snap.notes)



# ------------------------------------------------------------ dry run and the guide


def test_dry_run_lists_every_statement_and_connects_to_nothing():
    from typer.testing import CliRunner

    from ontokit.cli import app
    from ontokit.ir.io.sql import planned_statements

    planned = planned_statements("snowflake", database="ANALYTICS", schemas=["PUBLIC"])
    assert len(planned) == 7 and planned[-1].startswith("SELECT constraint_schema, constraint_name, unique_")
    assert all(s.startswith("SHOW ") or ".INFORMATION_SCHEMA." in s for s in planned)

    # The statements a real run sends are among the planned ones, whichever path it takes.
    for kwargs in ({}, {"imported_keys": RuntimeError("unsupported")}):
        conn = FakeSnowflake(routes(**kwargs))
        extract_snowflake(conn, database="ANALYTICS", schemas=["PUBLIC"], captured_at=T0)
        assert {" ".join(s.split()) for s in conn.statements} <= set(planned)

    out = CliRunner().invoke(app, ["sql", "snapshot", "--engine", "snowflake", "--database", "ANALYTICS",
                                   "--schema", "PUBLIC", "--dry-run"])  # works without the driver
    assert out.exit_code == 0 and "nothing was connected to or run" in out.output
    assert all(f"{s};" in out.output for s in planned)
    assert len(planned_statements("snowflake")) == 8  # plus SELECT CURRENT_DATABASE()
    assert len(planned_statements("postgres")) == 6 and len(planned_statements("duckdb")) == 5


def test_the_admin_guide_lists_exactly_the_statements_the_tool_sends():
    from ontokit.ir.io.sql import planned_statements
    from ontokit.paths import REPO_ROOT

    guide = (REPO_ROOT / "SNOWFLAKE-SNAPSHOT.md").read_text()
    block = guide.split("```sql\n", 1)[1].split("```", 1)[0]
    listed = [line.removesuffix(";") for line in block.strip().splitlines()]
    assert listed == planned_statements("snowflake", database="ANALYTICS", schemas=["PUBLIC"])


def test_snowflake_connection_failure_points_at_the_connector_config(monkeypatch):
    import sys
    import types

    from ontokit.ir.io.sql.connect import ConnectError, connect

    def refuse(**kwargs):
        raise RuntimeError(f"Connection {kwargs.get('connection_name', 'default')!r} not found in config files")

    package, connector = types.ModuleType("snowflake"), types.ModuleType("snowflake.connector")
    connector.connect, package.connector = refuse, connector
    monkeypatch.setitem(sys.modules, "snowflake", package)
    monkeypatch.setitem(sys.modules, "snowflake.connector", connector)
    for name, phrase in (("analytics", "the connection named 'analytics'"), (None, "a default connection")):
        try:
            connect("snowflake", connection=name)
        except ConnectError as exc:
            assert phrase in str(exc) and "not found in config files" in str(exc)
            assert "connections.toml" in str(exc) and "SNOWFLAKE-SNAPSHOT.md" in str(exc)
        else:
            raise AssertionError("expected ConnectError")

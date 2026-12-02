"""The Postgres extractor against a real server.

Starts a throwaway cluster in a temp directory (Unix socket only, no TCP port) with the
`initdb` and `pg_ctl` on PATH, and removes it afterwards. Skipped if Postgres or the
[postgres] extra is not installed, or if the server cannot start (a sandbox that denies
shared memory). Nothing connects to any existing database.
"""

import importlib.util
import json
import shutil
import subprocess
import tempfile

import pytest
from okhelpers import SHOP_DDL, T0, shape, shop_duckdb

from ontokit.ir.io.sql import extract_duckdb, extract_postgres, import_snapshot

pytestmark = pytest.mark.postgres
PORT = "54329"

EXTRAS = [
    # Declared subtyping, and a partitioned table (its partitions are storage, not concepts).
    "CREATE TABLE vehicles (id INTEGER PRIMARY KEY, wheels INTEGER)",
    "CREATE TABLE trucks (payload_kg NUMERIC) INHERITS (vehicles)",
    "CREATE TABLE events (id INTEGER, at DATE) PARTITION BY RANGE (at)",
    "CREATE TABLE events_2026 PARTITION OF events FOR VALUES FROM ('2026-01-01') TO ('2027-01-01')",
    # Uniqueness from an index alone; partial and expression indexes do not count.
    "CREATE UNIQUE INDEX addresses_city_postcode ON addresses (city, postcode)",
    "CREATE UNIQUE INDEX tags_label_lower ON tags (lower(label))",
    "CREATE UNIQUE INDEX products_price_positive ON products (price) WHERE price > 0",
    # A foreign key that existing rows were never checked against.
    "ALTER TABLE audit_log ADD CONSTRAINT audit_tenant_fk FOREIGN KEY (tenant_id) REFERENCES customers(id) NOT VALID",
    # A domain is classified by its base type; an enum is read through a domain.
    "CREATE DOMAIN money_amount AS NUMERIC(12,2)",
    "CREATE DOMAIN status_domain AS order_status",
    "ALTER TABLE products ADD COLUMN list_price money_amount, ADD COLUMN state status_domain, ADD COLUMN sizes INTEGER[]",
    # Another schema, a materialized view, a dropped column.
    "CREATE SCHEMA crm",
    "CREATE TABLE crm.leads (id INTEGER PRIMARY KEY, junk TEXT, customer_id INTEGER REFERENCES public.customers(id))",
    "ALTER TABLE crm.leads DROP COLUMN junk",
    "CREATE MATERIALIZED VIEW order_counts AS SELECT customer_id, count(*) AS n FROM orders GROUP BY 1",
    # A role that owns nothing and may only connect: the usual analyst case.
    "CREATE ROLE reader LOGIN",
]


@pytest.fixture(scope="module")
def server():
    if not importlib.util.find_spec("psycopg"):
        pytest.skip("needs the [postgres] extra (uv sync --extra postgres)")
    if not (shutil.which("initdb") and shutil.which("pg_ctl")):
        pytest.skip("no local Postgres (initdb, pg_ctl) on PATH")
    root = tempfile.mkdtemp(prefix="okpg")
    data = f"{root}/data"
    try:
        made = subprocess.run(["initdb", "-D", data, "-U", "owner", "-A", "trust", "-E", "UTF8", "--no-locale"],
                              capture_output=True, text=True)
        if made.returncode != 0:
            pytest.skip(f"initdb failed (sandboxed?): {made.stderr.strip().splitlines()[-1][:200]}")
        options = f"-c listen_addresses='' -c unix_socket_directories={root} -c port={PORT}"
        started = subprocess.run(["pg_ctl", "-D", data, "-o", options, "-l", f"{root}/log", "-w", "start"],
                                 capture_output=True, text=True)
        if started.returncode != 0:
            pytest.skip(f"could not start Postgres: {started.stdout.strip()[-200:]}")
        try:
            yield f"host={root} port={PORT} dbname=postgres"
        finally:
            subprocess.run(["pg_ctl", "-D", data, "-m", "immediate", "stop"], capture_output=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def connect(dsn, user="owner", **kw):
    import psycopg

    return psycopg.connect(f"{dsn} user={user}", **kw)


@pytest.fixture(scope="module")
def snapshots(server):
    """(core schema only, with the Postgres-only extras, the extras as seen by `reader`)."""
    with connect(server, autocommit=True) as conn:
        for statement in SHOP_DDL:
            conn.execute(statement)
        core = extract_postgres(conn, captured_at=T0)
        for statement in EXTRAS:
            conn.execute(statement)
        full = extract_postgres(conn, captured_at=T0)
        version = conn.execute("SHOW server_version").fetchone()[0]
    with connect(server, user="reader") as conn:
        conn.read_only = True
        as_reader = extract_postgres(conn, captured_at=T0)
    print(f"\nPostgreSQL {version}")
    return core, full, as_reader


def test_the_same_schema_imports_the_same_from_postgres_and_duckdb(snapshots):
    core, _, _ = snapshots
    assert (core.engine, core.database) == ("postgres", "postgres")
    pg, pg_report = import_snapshot(core)
    duck, duck_report = import_snapshot(extract_duckdb(shop_duckdb(), captured_at=T0))
    assert shape(pg) == shape(duck)
    as_public = lambda v: json.loads(json.dumps(v).replace("main.", "public."))  # noqa: E731
    for key in ("entities", "attributes", "references", "junction_tables", "subtype_candidates",
                "tables_without_keys", "views_skipped", "unenforced_references"):
        assert pg_report[key] == as_public(duck_report[key]), key
    customers = {t.name: t for t in core.tables}["customers"]
    assert customers.comment == "People who have placed at least one order"
    assert customers.column("lifetime_value").data_type == "numeric(10,2)"
    status = {t.name: t for t in core.tables}["orders"].column("status")
    assert (status.data_type, status.type_class, status.enum_values) == (
        "order_status", "enum", ["pending", "shipped", "cancelled"])


def test_postgres_only_catalog_features(snapshots):
    _, full, _ = snapshots
    tables = {f"{t.schema_name}.{t.name}": t for t in full.tables}
    assert "public.events" in tables and "public.events_2026" not in tables  # partitions are left out
    assert tables["public.order_counts"].kind == "view"                      # a materialized view

    trucks = tables["public.trucks"]
    assert [(p.schema_name, p.name) for p in trucks.inherits] == [("public", "vehicles")]
    assert {c.name: c.inherited for c in trucks.columns} == {"id": True, "wheels": True, "payload_kg": False}

    assert [k.columns for k in tables["public.addresses"].unique_keys] == [["city", "postcode"]]
    assert tables["public.tags"].unique_keys == []                           # expression index
    assert [k.columns for k in tables["public.products"].unique_keys] == [["sku"]]  # partial index ignored

    (fk,) = tables["public.audit_log"].foreign_keys
    assert (fk.name, fk.columns, fk.ref_table, fk.enforced) == ("audit_tenant_fk", ["tenant_id"], "customers", False)
    assert all(fk.enforced for fk in tables["public.orders"].foreign_keys)

    products = tables["public.products"]
    assert (products.column("list_price").data_type, products.column("list_price").type_class) == ("money_amount", "number")
    assert (products.column("state").type_class, products.column("state").enum_values) == (
        "enum", ["pending", "shipped", "cancelled"])
    assert products.column("sizes").type_class == "array"

    leads = tables["crm.leads"]
    assert [(c.name, c.position) for c in leads.columns] == [("id", 1), ("customer_id", 2)]  # dropped column gone
    (fk,) = leads.foreign_keys
    assert (fk.ref_schema, fk.ref_table) == ("public", "customers")


def test_postgres_import_uses_inheritance_and_marks_the_unvalidated_key(snapshots):
    _, full, _ = snapshots
    g, report = import_snapshot(full)
    g.validate()
    trucks, vehicles = g.resolve("postgres:postgres.public.trucks"), g.resolve("postgres:postgres.public.vehicles")
    assert g.parents(trucks.id) == [vehicles.id] and report["is_a"] == 1
    (ev,) = g.evidence_for(next(r.id for r in g.relations.values() if r.kind == "is_a"))
    assert ev.test == "declared_table_inheritance"
    # The child keeps only its own column; the inherited ones belong to the parent.
    own = [g.concepts[r.target].labels[0].text for r in g.relations.values()
           if r.kind == "has_attribute" and r.sources == [trucks.id]]
    assert own == ["payload kg"]
    assert report["unenforced_references"] == 1
    audit = next(r for r in g.relations.values() if r.predicate == "tenant_id")
    assert g.evidence_for(audit.id)[0].value == 0.0
    cross = next(r for r in g.relations.values() if r.sources == [g.resolve("postgres:postgres.crm.leads").id]
                 and r.kind == "references")
    assert cross.target == g.resolve("postgres:postgres.public.customers").id


def test_a_role_that_owns_nothing_sees_the_same_catalog(snapshots, server):
    """`information_schema` would hide these constraints from `reader`; `pg_catalog` does not."""
    _, full, as_reader = snapshots
    assert as_reader == full
    with connect(server, user="reader") as conn:
        hidden = conn.execute("SELECT count(*) FROM information_schema.table_constraints "
                              "WHERE constraint_type = 'FOREIGN KEY'").fetchone()[0]
        assert hidden == 0 and sum(len(t.foreign_keys) for t in as_reader.tables) == 11
        only = extract_postgres(conn, schemas=["crm"], captured_at=T0)
    assert [t.name for t in only.tables] == ["leads"]
    _, report = import_snapshot(only)
    assert report["dangling_foreign_keys"] == ["crm.leads(customer_id) -> public.customers"]


def test_postgres_and_a_snowflake_copy_merge_with_no_settings(snapshots):
    """Postgres folds names to lower case and Snowflake to upper, and `public` meets
    `PUBLIC`, so the usual pair matches as it stands. The Snowflake side is canned rows."""
    from test_sql_snowflake import FakeSnowflake, routes

    from ontokit.ir.io.sql import extract_snowflake, import_snapshots

    core, _, _ = snapshots
    copy = extract_snowflake(FakeSnowflake(routes()), captured_at=T0)
    g, report = import_snapshots([core, copy])
    g.validate()
    merge = report["merge"]
    assert merge["matched_tables"] == 2 and merge["suggestions"] == [] and merge["relations_agreed"] == 1
    orders = g.resolve("postgres:postgres.public.orders")
    assert orders is g.resolve("snowflake:ANALYTICS.PUBLIC.ORDERS")
    rel = next(r for r in g.relations.values() if r.predicate == "customer_id" and r.sources == [orders.id])
    assert {g.datasets[e.dataset_id].name: e.value for e in g.evidence_for(rel.id)} == {
        "sql-catalog:postgres:postgres": 1.0, "sql-catalog:snowflake:ANALYTICS": 0.0}
    # The copy's own tables, and its key to a table Postgres does not have, are kept.
    assert g.resolve("snowflake:ANALYTICS.PUBLIC.LEDGER") and report["references"] == 8 + 2

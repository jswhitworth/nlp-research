"""Seeding a graph from a database catalog: snapshot format, DuckDB extraction, the
import rules, storage, CLI and MCP. Everything here runs on an in-memory DuckDB."""

import importlib.util
import json
from datetime import timedelta

import pytest
from okhelpers import SQL_FIXTURE, T0, shop_duckdb
from pydantic import ValidationError
from typer.testing import CliRunner

from ontokit import api, mcp_server
from ontokit.cli import app
from ontokit.ir import store
from ontokit.ir.io.sql import (Column, ExtractError, ForeignKey, Key, SchemaSnapshot, Table,
                               classify_type, extract_duckdb, import_snapshot)
from ontokit.ir.io.sql.importer import table_concept_id

run = CliRunner().invoke


@pytest.fixture
def snapshot():
    return extract_duckdb(shop_duckdb(), captured_at=T0)


@pytest.fixture
def shop(snapshot):
    return import_snapshot(snapshot)


def lab(g, cid):
    return g.concepts[cid].labels[0].text


def references(g):
    return {(lab(g, r.sources[0]), lab(g, r.target), r.predicate): r
            for r in g.relations.values() if r.kind == "references"}


# ----------------------------------------------------------------------- snapshot


def test_classify_type_across_engines():
    cases = {"boolean": ["BOOLEAN", "bool"],
             "number": ["integer", "NUMBER", "numeric(10,2)", "DECIMAL(10,2)", "double precision", "FLOAT", "bigint"],
             "date": ["date", "DATE"],
             "timestamp": ["timestamp without time zone", "TIMESTAMP_NTZ", "TIMESTAMP WITH TIME ZONE", "datetime"],
             "time": ["time without time zone", "TIME"],
             "interval": ["interval"],
             "text": ["character varying(255)", "TEXT", "VARCHAR", "citext"],
             "json": ["jsonb", "VARIANT", "OBJECT", "STRUCT(a INTEGER)"],
             "array": ["integer[]", "ARRAY", "VARCHAR[]"],
             "enum": ["ENUM('a', 'b')"],
             "spatial": ["GEOGRAPHY", "point"],
             "other": ["tsvector", "order_status"]}
    for expected, names in cases.items():
        for name in names:
            assert classify_type(name) == expected, name


def test_extraction_matches_the_committed_snapshot(snapshot):
    """The fixture doubles as the documented example of the snapshot format."""
    assert snapshot == SchemaSnapshot.load(SQL_FIXTURE)
    assert snapshot.sha256() == SchemaSnapshot.load(SQL_FIXTURE).sha256()


def test_snapshot_holds_the_catalog_and_no_rows(snapshot):
    con = shop_duckdb()
    con.execute("INSERT INTO customers VALUES (1, 'secret@example.com', 'Private Person', true, NULL, 9.5)")
    with_rows = extract_duckdb(con, captured_at=T0)
    assert with_rows == snapshot  # rows change nothing
    assert "secret@example.com" not in json.dumps(with_rows.model_dump(mode="json"))

    tables = {t.name: t for t in snapshot.tables}
    assert snapshot.engine == "duckdb" and snapshot.database == "memory" and len(tables) == 11
    assert tables["active_customers"].kind == "view" and not tables["active_customers"].primary_key
    customers = tables["customers"]
    assert customers.comment == "People who have placed at least one order"
    assert customers.primary_key.columns == ["id"] and customers.primary_key.enforced
    assert [k.columns for k in customers.unique_keys] == [["email"]]
    assert customers.column("lifetime_value").comment == "Total paid, in USD"
    assert [(c.name, c.type_class, c.nullable) for c in customers.columns[:4]] == [
        ("id", "number", False), ("email", "text", False), ("name", "text", True), ("is_active", "boolean", False)]
    status = tables["orders"].column("status")
    assert status.type_class == "enum" and status.enum_values == ["pending", "shipped", "cancelled"]
    fks = {tuple(fk.columns): fk for fk in tables["orders"].foreign_keys}
    assert set(fks) == {("customer_id",), ("billing_address_id",), ("shipping_address_id",)}
    assert (fks[("customer_id",)].ref_table, fks[("customer_id",)].ref_columns) == ("customers", ["id"])
    assert tables["product_tags"].primary_key.columns == ["product_id", "tag_id"]


def test_snapshot_round_trips_and_its_hash_ignores_formatting(snapshot, tmp_path):
    path = tmp_path / "s.json"
    snapshot.dump(path)
    assert SchemaSnapshot.load(path) == snapshot
    path.write_text(json.dumps(json.loads(path.read_text())))  # same content, one line
    assert SchemaSnapshot.load(path).sha256() == snapshot.sha256()


def test_schema_filter():
    con = shop_duckdb()
    con.execute("CREATE SCHEMA crm")
    con.execute("CREATE TABLE crm.leads (id INTEGER PRIMARY KEY, customer_id INTEGER)")
    assert [t.ref for t in extract_duckdb(con, schemas=["crm"]).tables] == [("crm", "leads")]
    with pytest.raises(ExtractError, match="no tables found in schema"):
        extract_duckdb(con, schemas=["CRM"])


def test_snapshot_validation():
    col = Column(name="id", position=1, data_type="integer", nullable=False)
    assert col.type_class == "number"
    with pytest.raises(ValidationError, match="unknown column"):
        Table(schema_name="s", name="t", columns=[col], primary_key=Key(columns=["nope"], enforced=True))
    with pytest.raises(ValidationError, match="duplicate column"):
        Table(schema_name="s", name="t", columns=[col, col])
    with pytest.raises(ValidationError, match="as many ref_columns"):
        ForeignKey(columns=["a"], ref_schema="s", ref_table="t", ref_columns=[], enforced=True)
    with pytest.raises(ValidationError, match="needs a name"):
        ForeignKey(ref_schema="s", ref_table="t", enforced=False)
    table = Table(schema_name="s", name="t", columns=[col])
    with pytest.raises(ValidationError, match="duplicate tables"):
        SchemaSnapshot(engine="duckdb", database="d", captured_at=T0, extractor="x", tables=[table, table])


# ------------------------------------------------------------------- import rules


def test_tables_become_entities_and_columns_attributes(shop):
    g, report = shop
    g.validate()
    assert g.name == "sql-duckdb-memory"
    assert (report["entities"], report["attributes"], report["references"], report["is_a"]) == (9, 25, 8, 0)
    customers = g.resolve("duckdb:memory.main.customers")
    assert customers.type.kind == "hierarchy_node" and customers.source == "sql-catalog:duckdb"
    assert customers.definition == "People who have placed at least one order"
    assert customers.id.startswith("c_") and "customers" not in customers.id  # names are aliases
    items = g.resolve("duckdb:memory.main.order_items")
    assert lab(g, items.id) == "order items" and not items.labels[0].human_verified

    kinds = {c.aliases[0].value.removeprefix("memory.main."): (c.type.kind, getattr(c.type, "metric", None))
             for c in g.concepts.values()}
    assert kinds["customers.is_active"] == ("direction", None)
    assert kinds["orders.status"] == ("polytope", None)
    assert kinds["customers.lifetime_value"] == kinds["customers.signup_date"] == ("manifold", "linear")
    assert kinds["orders.placed_at"] == ("manifold", "linear")
    assert kinds["orders.delivery_window"] == ("manifold", "circular")
    assert kinds["customers.email"] == kinds["audit_log.payload"] == ("untyped", None)
    assert kinds["customers.id"] == ("untyped", None)        # a key on its own: an identifier
    assert kinds["order_items.quantity"] == ("manifold", "linear")
    assert kinds["audit_log.tenant_id"] == ("manifold", "linear")  # no key says otherwise
    # Foreign-key columns are relations, not attributes.
    assert "orders.customer_id" not in kinds and "order_items.order_id" not in kinds

    attrs = {lab(g, r.target): r for r in g.relations.values()
             if r.kind == "has_attribute" and r.sources == [customers.id]}
    assert set(attrs) == {"id", "email", "name", "is active", "signup date", "lifetime value"}
    assert (attrs["email"].cardinality, attrs["email"].optional) == ("one_to_one", False)
    assert (attrs["name"].cardinality, attrs["name"].optional) == ("many_to_one", True)
    assert g.resolve("duckdb:memory.main.customers.lifetime_value").definition == "Total paid, in USD"


def test_foreign_keys_become_references(shop):
    g, _ = shop
    refs = references(g)
    assert set(refs) == {
        ("orders", "customers", "customer_id"), ("orders", "addresses", "billing_address_id"),
        ("orders", "addresses", "shipping_address_id"), ("employees", "employees", "manager_id"),
        ("customer profiles", "customers", "customer_id"), ("order items", "orders", "order_id"),
        ("order items", "products", "product_id"), ("products", "tags", "product_tags")}
    r = refs[("orders", "customers", "customer_id")]
    assert (r.cardinality, r.optional) == ("many_to_one", False)
    assert refs[("orders", "addresses", "billing_address_id")].optional is True
    manager = refs[("employees", "employees", "manager_id")]
    assert manager.sources == [manager.target]  # an entity may reference itself


def test_pure_join_table_is_a_relation_but_one_with_a_payload_is_an_entity(shop):
    g, report = shop
    assert report["junction_tables"] == ["main.product_tags"]
    with pytest.raises(KeyError):
        g.resolve("duckdb:memory.main.product_tags")
    link = references(g)[("products", "tags", "product_tags")]
    assert (link.cardinality, link.optional) == ("many_to_many", True)
    assert g.resolve("duckdb:memory.main.order_items")  # has a quantity: stays an entity


def test_a_join_table_that_something_references_stays_an_entity():
    con = shop_duckdb()
    con.execute("CREATE TABLE tag_notes (product_id INTEGER, tag_id INTEGER, note VARCHAR, "
                "FOREIGN KEY (product_id, tag_id) REFERENCES product_tags(product_id, tag_id))")
    g, report = import_snapshot(extract_duckdb(con, captured_at=T0))
    assert report["junction_tables"] == []
    assert ("tag notes", "product tags", "product_id,tag_id") in references(g)


def test_shared_primary_key_is_a_candidate_not_a_subtype(snapshot, shop):
    g, report = shop
    assert report["subtype_candidates"] == [["main.customer_profiles", "main.customers"]]
    assert references(g)[("customer profiles", "customers", "customer_id")].cardinality == "one_to_one"
    assert not [r for r in g.relations.values() if r.kind == "is_a"]

    promoted, report2 = import_snapshot(snapshot, shared_pk_is_a=True)
    (is_a,) = [r for r in promoted.relations.values() if r.kind == "is_a"]
    assert (lab(promoted, is_a.sources[0]), lab(promoted, is_a.target)) == ("customer profiles", "customers")
    assert is_a.source == "sql-catalog:duckdb:shared-primary-key" and report2["is_a"] == 1
    (ev,) = promoted.evidence_for(is_a.id)
    assert ev.test == "shared_primary_key" and "does not establish" in ev.claim


def test_every_declared_relation_carries_l0_evidence(snapshot, shop):
    g, report = shop
    declared = [r for r in g.relations.values() if r.kind != "has_attribute"]
    assert len(g.evidence) == len(declared) == 8
    for r in declared:
        (ev,) = g.evidence_for(r.id)
        assert ev.level == 0 and ev.metric == "enforced" and ev.value == 1.0
        assert ev.recorded_at == snapshot.captured_at
    (ds,) = g.datasets.values()
    assert ds.sha256 == snapshot.sha256() == report["sources"][0]["snapshot_sha256"] and ds.n_items == 11
    assert {e.dataset_id for e in g.evidence.values()} == {ds.id}
    assert report["unenforced_references"] == 0
    tests = {e.test for e in g.evidence.values()}
    assert tests == {"declared_foreign_key", "declared_junction_table"}


def test_report_says_what_the_rules_could_not_use(snapshot, shop):
    _, report = shop
    assert report["tables_without_keys"] == ["main.audit_log"] and report["views_skipped"] == 1
    assert report["dangling_foreign_keys"] == []

    with_views, r2 = import_snapshot(snapshot, include_views=True)
    assert r2["views_skipped"] == 0 and r2["entities"] == 10
    assert with_views.resolve("duckdb:memory.main.active_customers.email")

    # A foreign key to a table outside the snapshot cannot be a relation; its column stays.
    partial = snapshot.model_copy(update={"tables": [t for t in snapshot.tables if t.name != "customers"]})
    g, r3 = import_snapshot(partial)
    assert "main.orders(customer_id) -> main.customers" in r3["dangling_foreign_keys"]
    assert g.resolve("duckdb:memory.main.orders.customer_id")


def test_import_is_deterministic_and_ids_survive_a_new_snapshot(snapshot, shop):
    g, _ = shop
    again, _ = import_snapshot(snapshot)
    assert again == g and again.content_hash() == g.content_hash()

    later = snapshot.model_copy(update={"captured_at": T0 + timedelta(days=1)})
    g2, _ = import_snapshot(later)
    assert set(g2.concepts) == set(g.concepts) and set(g2.relations) == set(g.relations)
    assert g2.concepts == g.concepts and g2.relations == g.relations  # same catalog, same records
    assert set(g2.evidence) != set(g.evidence)  # evidence belongs to the snapshot it came from
    assert table_concept_id(snapshot, "main", "orders") == g.resolve("duckdb:memory.main.orders").id


# --------------------------------------------------------------- store, CLI, MCP


def test_store_round_trip_and_sql_over_relations(shop):
    g, _ = shop
    store.save(g)
    assert store.load(g.name) == g
    con = store.connect(g.name)
    rows = con.execute("SELECT predicate, cardinality FROM relations WHERE kind = 'references' "
                       "ORDER BY predicate").fetchall()
    assert ("customer_id", "many_to_one") in rows and ("product_tags", "many_to_many") in rows
    assert con.execute("SELECT count(*) FROM concepts WHERE kind = 'untyped'").fetchone()[0] > 0


def test_cli_snapshot_import_show(tmp_path):
    db, snap = tmp_path / "shop.duckdb", tmp_path / "shop.json"
    shop_duckdb(db).close()
    out = run(app, ["sql", "snapshot", "--engine", "duckdb", "--path", str(db), "-o", str(snap)])
    assert out.exit_code == 0, out.output
    assert "duckdb shop: 10 tables (9 with a primary key), 1 views, 9 foreign keys (9 enforced)" in out.output

    out = run(app, ["sql", "import", str(snap)])
    assert out.exit_code == 0, out.output
    assert "sql-duckdb-shop: 9 entities, 25 attributes, 8 references (0 declared but not enforced), 0 is_a" in out.output
    assert "join tables read as relations (1): main.product_tags" in out.output
    assert "main.customer_profiles is a kind of main.customers?" in out.output
    assert "tables with no keys at all (1): main.audit_log" in out.output and "views skipped: 1" in out.output
    report = json.loads(run(app, ["sql", "import", str(snap), "--json"]).output)  # replaces the graph
    assert report["entities"] == 9 and [g["name"] for g in api.list_graphs()] == ["sql-duckdb-shop"]

    shown = run(app, ["concepts", "show", "duckdb:shop.main.orders", "-g", "sql-duckdb-shop"])
    assert shown.exit_code == 0, shown.output
    assert "status  [polytope; many_to_one]" in shown.output
    assert "customers  [customer_id; many_to_one; enforced in duckdb:shop]" in shown.output
    assert "addresses  [billing_address_id; many_to_one; optional; enforced in duckdb:shop]" in shown.output
    assert "referenced by:" in shown.output
    assert "order items  [order_id; many_to_one; enforced in duckdb:shop]" in shown.output

    doc = json.loads(run(app, ["export", "jsonld", "-g", "sql-duckdb-shop"]).output)
    link = next(n for n in doc["@graph"] if n.get("predicate") == "product_tags")
    assert link["relationKind"] == "references" and link["cardinality"] == "many_to_many"


def test_cli_errors_are_messages(tmp_path):
    cases = [(["sql", "snapshot", "--engine", "oracle", "-o", "x.json"], "unknown engine"),
             (["sql", "snapshot", "--engine", "duckdb", "-o", "x.json"], "needs --path"),
             (["sql", "snapshot", "--engine", "duckdb", "--path", "x"], "give the snapshot file to write"),
             (["sql", "snapshot", "--engine", "duckdb", "--path", str(tmp_path / "no.duckdb"), "-o", "x.json"], "no DuckDB file"),
             (["sql", "snapshot", "--engine", "duckdb", "--path", "x", "--database", "D", "-o", "x.json"], "applies to Snowflake"),
             (["sql", "snapshot", "--engine", "postgres", "--dsn-env", "ONTOKIT_NO_SUCH_VAR", "-o", "x.json"],
              "ONTOKIT_NO_SUCH_VAR is not set" if importlib.util.find_spec("psycopg") else "Postgres needs its driver"),
             (["sql", "import", str(tmp_path / "missing.json")], "FileNotFoundError")]
    if not importlib.util.find_spec("snowflake"):
        cases.append((["sql", "snapshot", "--engine", "snowflake", "-o", "x.json"], "Snowflake needs its driver"))
    for args, message in cases:
        result = run(app, args)
        assert result.exit_code == 1 and message in result.output, (args, result.output)
        assert result.exception.__class__ is SystemExit


def test_mcp_show_concept_lists_domain_relations(shop):
    import asyncio

    g, _ = shop
    store.save(g)
    result = asyncio.run(mcp_server.server.call_tool("show_concept", {"graph": g.name, "concept": "duckdb:memory.main.orders"}))
    assert not result.is_error
    shown = result.structured_content or json.loads(result.content[0].text)
    out = [(r["kind"], r["direction"], r["other"]["label"], r["predicate"]) for r in shown["relations"]]
    assert ("references", "out", "customers", "customer_id") in out
    assert ("references", "in", "order items", "order_id") in out
    assert ("has_attribute", "out", "status", None) in out
    assert all(r["enforced"] is True for r in shown["relations"] if r["kind"] == "references")

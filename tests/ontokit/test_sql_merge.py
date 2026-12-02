"""Importing several catalogs of the same data as one graph.

The second catalog is a Snowflake-style copy of the sample schema: upper-case names, a
different schema name, an `RO_` prefix on some tables, no enforced keys, one column the
load added and one table that exists only there.
"""

import json

import pytest
from okhelpers import T0, shop_duckdb
from typer.testing import CliRunner

from ontokit.cli import app
from ontokit.ir import store
from ontokit.ir.io.sql import SchemaSnapshot, extract_duckdb, import_snapshot, import_snapshots

run = CliRunner().invoke
PREFIXED = {"orders", "order_items"}
SF = "snowflake:ANALYTICS"
PG = "duckdb:memory"   # stands in for the operational database: it enforces its keys


def warehouse_copy(source: SchemaSnapshot, *, declare=(), keep_plain=()) -> SchemaSnapshot:
    """`source` as a warehouse would hold it. `declare` names foreign keys (by table) that
    the copy also declares, unenforced; `keep_plain` adds an unprefixed twin of a table."""
    def name(table):
        return ("RO_" if table in PREFIXED else "") + table.upper()

    tables = []
    for t in source.model_dump(mode="json")["tables"]:
        if t["kind"] != "table":
            continue
        original = t["name"]
        for c in t["columns"]:
            c.update(name=c["name"].upper(), enum_values=None, type_class=None,
                     data_type={"enum": "TEXT", "number": "NUMBER", "boolean": "BOOLEAN"}.get(
                         c["type_class"], c["data_type"].upper()))
        fks = [{**fk, "columns": [c.upper() for c in fk["columns"]], "ref_schema": "PUBLIC",
                "ref_table": name(fk["ref_table"]), "ref_columns": [c.upper() for c in fk["ref_columns"]],
                "enforced": False, "rely": False}
               for fk in t["foreign_keys"]] if original in declare else []
        t.update(schema_name="PUBLIC", name=name(original), primary_key=None, unique_keys=[],
                 foreign_keys=fks, comment=None)
        if original == "customers":
            t["columns"][2]["comment"] = "Full name as entered at signup"
        if original in ("customers", "product_tags"):
            t["columns"].append({"name": "_LOADED_AT", "position": len(t["columns"]) + 1,
                                 "data_type": "TIMESTAMP_NTZ", "nullable": True})
        tables.append(t)
        if original in keep_plain:
            tables.append({**json.loads(json.dumps(t)), "name": original.upper(), "foreign_keys": []})
    tables.append({"schema_name": "PUBLIC", "name": "DAILY_SALES", "kind": "table",
                   "columns": [{"name": "DAY", "position": 1, "data_type": "DATE", "nullable": False},
                               {"name": "REVENUE", "position": 2, "data_type": "NUMBER", "nullable": True}]})
    return SchemaSnapshot.model_validate({
        "engine": "snowflake", "database": "ANALYTICS", "captured_at": T0.isoformat(), "extractor": "test",
        "tables": sorted(tables, key=lambda t: t["name"])})


@pytest.fixture
def source():
    return extract_duckdb(shop_duckdb(), captured_at=T0)


@pytest.fixture
def copy(source):
    return warehouse_copy(source)


SETTINGS = dict(strip_prefixes=["RO_"], schema_map={"main": "PUBLIC"})


def lab(g, cid):
    return g.concepts[cid].labels[0].text


def test_nothing_is_matched_by_guessing_but_the_report_says_what_would_match(source, copy):
    g, report = import_snapshots([source, copy])
    merge = report["merge"]
    assert merge["matched_tables"] == 0 and report["entities"] == 9 + 11
    assert len(merge["unmatched_tables"][PG]) == 10 and len(merge["unmatched_tables"][SF]) == 11
    assert merge["suggestions"][0] == "--schema-map main=PUBLIC  (the same table name appears in both for 8 table(s))"
    assert merge["suggestions"][1].startswith("--strip-prefix RO_  (would match 2 more table(s), e.g. RO_ORDER")
    assert len(merge["suggestions"]) == 2  # `product_tags` is not `tags` behind a `product_` prefix

    # With the schemas mapped, the prefix is the only thing left to say.
    _, report = import_snapshots([source, copy], schema_map={"main": "PUBLIC"})
    assert report["merge"]["matched_tables"] == 8
    assert [s.split("  ")[0] for s in report["merge"]["suggestions"]] == ["--strip-prefix RO_"]
    assert report["merge"]["unmatched_tables"][PG] == ["main.order_items", "main.orders"]


def test_matched_tables_become_one_concept_with_an_alias_per_catalog(source, copy):
    g, report = import_snapshots([source, copy], **SETTINGS)
    g.validate()
    assert g.name == "sql-duckdb-snowflake-memory"
    merge = report["merge"]
    assert merge["matched_tables"] == 10 and merge["suggestions"] == [] and merge["ambiguous_names"] == []
    assert merge["unmatched_tables"] == {PG: [], SF: ["PUBLIC.DAILY_SALES"]}
    assert [(s["source"], s["tables"]) for s in report["sources"]] == [(PG, 10), (SF, 11)]

    alone, _ = import_snapshot(source)
    orders = g.resolve("duckdb:memory.main.orders")
    assert orders is g.resolve("snowflake:ANALYTICS.PUBLIC.RO_ORDERS")
    assert orders.id == alone.resolve("duckdb:memory.main.orders").id   # the first catalog names it
    assert [label.text for label in orders.labels] == ["orders", "ro orders"]
    assert set(alone.concepts) <= set(g.concepts) and report["entities"] == 10

    name = g.resolve("snowflake:ANALYTICS.PUBLIC.CUSTOMERS.NAME")
    assert name is g.resolve("duckdb:memory.main.customers.name")
    assert name.definition == "Full name as entered at signup"            # only the copy documents it
    assert g.resolve("duckdb:memory.main.customers").definition == "People who have placed at least one order"
    loaded = g.resolve("snowflake:ANALYTICS.PUBLIC.CUSTOMERS._LOADED_AT")  # only the copy has it
    assert [a.scheme for a in loaded.aliases] == ["snowflake"] and loaded.source == "sql-catalog:snowflake"
    assert g.resolve("snowflake:ANALYTICS.PUBLIC.DAILY_SALES").source == "sql-catalog:snowflake"
    assert len(g.datasets) == 2


def test_the_copy_gains_the_relations_only_the_source_declares(source, copy):
    g, report = import_snapshots([source, copy], **SETTINGS)
    assert report["references"] == 8 and report["unenforced_references"] == 0
    assert report["merge"]["relations_gained"] == {PG: 0, SF: 8} and report["merge"]["relations_agreed"] == 0
    assert report["junction_tables"] == ["main.product_tags"]  # the copy's extra column changes nothing
    ro_orders, customers = g.resolve(f"{SF}.PUBLIC.RO_ORDERS"), g.resolve(f"{SF}.PUBLIC.CUSTOMERS")
    (rel,) = [r for r in g.relations.values() if r.kind == "references"
              and r.sources == [ro_orders.id] and r.target == customers.id]
    assert (rel.predicate, rel.cardinality, rel.optional) == ("customer_id", "many_to_one", False)
    (ev,) = g.evidence_for(rel.id)
    assert ev.value == 1.0 and g.datasets[ev.dataset_id].name == "sql-catalog:duckdb:memory"
    # Foreign-key columns are relations in the merged graph, though the copy declares no key.
    with pytest.raises(KeyError):
        g.resolve(f"{SF}.PUBLIC.RO_ORDERS.CUSTOMER_ID")


def test_a_relation_both_catalogs_declare_has_evidence_from_each(source):
    g, report = import_snapshots([source, warehouse_copy(source, declare=["orders"])], **SETTINGS)
    assert report["references"] == 8 and report["merge"]["relations_agreed"] == 3
    assert report["merge"]["relations_gained"][SF] == 5 and report["unenforced_references"] == 0
    rel = next(r for r in g.relations.values() if r.predicate == "customer_id"
               and r.sources == [g.resolve("duckdb:memory.main.orders").id])
    by_catalog = {g.datasets[e.dataset_id].name: e.value for e in g.evidence_for(rel.id)}
    assert by_catalog == {"sql-catalog:duckdb:memory": 1.0, "sql-catalog:snowflake:ANALYTICS": 0.0}

    store.save(g)
    shown = run(app, ["concepts", "show", f"{SF}.PUBLIC.RO_ORDERS", "-g", g.name])
    assert shown.exit_code == 0, shown.output
    assert ("customers  [customer_id; many_to_one; enforced in duckdb:memory; "
            "declared in snowflake:ANALYTICS, not enforced]") in shown.output
    assert "order items  [order_id; many_to_one; enforced in duckdb:memory]" in shown.output


def test_order_decides_names_not_what_is_known(source, copy):
    """With the copy first its names lead, but keys and types still come from the source."""
    g, report = import_snapshots([copy, source], **SETTINGS)
    orders = g.resolve(f"{SF}.PUBLIC.RO_ORDERS")
    assert orders.id == import_snapshot(copy)[0].resolve(f"{SF}.PUBLIC.RO_ORDERS").id
    assert [label.text for label in orders.labels] == ["ro orders", "orders"]
    assert g.resolve(f"{SF}.PUBLIC.RO_ORDERS.STATUS").type.kind == "polytope"   # TEXT in the copy, an enum at source
    assert g.resolve(f"{SF}.PUBLIC.CUSTOMERS.ID").type.kind == "untyped"        # a key at source
    assert g.resolve(f"{SF}.PUBLIC.CUSTOMERS.LIFETIME_VALUE").type.kind == "manifold"
    assert report["references"] == 8 and report["merge"]["relations_gained"] == {SF: 8, PG: 0}
    both, _ = import_snapshots([source, copy], **SETTINGS)
    relations = lambda graph: sorted((lab(graph, r.sources[0]).removeprefix("ro "), lab(graph, r.target).removeprefix("ro "),
                                      (r.predicate or "").lower(), r.cardinality) for r in graph.relations.values()
                                     if r.kind == "references")  # noqa: E731
    assert relations(g) == relations(both)


def test_a_prefixed_table_is_not_merged_over_its_unprefixed_twin(source):
    copy = warehouse_copy(source, keep_plain=["orders"])     # the copy has ORDERS and RO_ORDERS
    g, report = import_snapshots([source, copy], **SETTINGS)
    assert report["merge"]["ambiguous_names"] == ["snowflake:ANALYTICS PUBLIC.RO_ORDERS"]
    assert g.resolve(f"{SF}.PUBLIC.ORDERS") is g.resolve("duckdb:memory.main.orders")
    assert g.resolve(f"{SF}.PUBLIC.RO_ORDERS") is not g.resolve("duckdb:memory.main.orders")
    assert "PUBLIC.RO_ORDERS" in report["merge"]["unmatched_tables"][SF]


def test_snapshots_of_one_database_taken_schema_by_schema_join_up(source):
    """A key that crosses schemas dangles in a one-schema snapshot and resolves when the
    other schema's snapshot is imported with it. (DuckDB has no such keys, so the second
    snapshot is written by hand.)"""
    crm = SchemaSnapshot.model_validate({
        "engine": "duckdb", "database": "memory", "captured_at": T0.isoformat(), "extractor": "test",
        "tables": [{"schema_name": "crm", "name": "leads",
                    "columns": [{"name": "id", "position": 1, "data_type": "INTEGER", "nullable": False},
                                {"name": "customer_id", "position": 2, "data_type": "INTEGER", "nullable": True}],
                    "primary_key": {"columns": ["id"], "enforced": True},
                    "foreign_keys": [{"name": "leads_customer", "columns": ["customer_id"], "ref_schema": "main",
                                      "ref_table": "customers", "ref_columns": ["id"], "enforced": True}]}]})
    _, alone = import_snapshot(crm)
    assert alone["dangling_foreign_keys"] == ["crm.leads(customer_id) -> main.customers"]
    g, report = import_snapshots([source, crm])
    assert report["dangling_foreign_keys"] == [] and report["references"] == 9
    assert report["merge"]["matched_tables"] == 0 and report["merge"]["suggestions"] == []
    leads = g.resolve("duckdb:memory.crm.leads")
    assert [lab(g, r.target) for r in g.relations.values() if r.kind == "references" and r.sources == [leads.id]] == ["customers"]


def test_cli_merges_and_prints_the_suggestions(source, copy, tmp_path):
    a, b = tmp_path / "source.json", tmp_path / "copy.json"
    source.dump(a)
    copy.dump(b)
    out = run(app, ["sql", "import", str(a), str(b)])
    assert out.exit_code == 0, out.output
    assert "matched across catalogs: 0 tables" in out.output
    assert "suggestion: --schema-map main=PUBLIC" in out.output and "suggestion: --strip-prefix RO_" in out.output

    out = run(app, ["sql", "import", str(a), str(b), "--schema-map", "main=PUBLIC", "--strip-prefix", "RO_"])
    assert out.exit_code == 0, out.output
    assert "sql-duckdb-snowflake-memory: 10 entities" in out.output and "8 references (0 declared but not enforced)" in out.output
    assert "catalogs: duckdb:memory (10 tables); snowflake:ANALYTICS (11 tables)" in out.output
    assert "matched across catalogs: 10 tables; relations declared by more than one catalog: 0" in out.output
    assert "relations between snowflake:ANALYTICS tables that only another catalog declares: 8" in out.output
    assert "only in snowflake:ANALYTICS (1): PUBLIC.DAILY_SALES" in out.output and "suggestion" not in out.output

    bad = run(app, ["sql", "import", str(a), str(b), "--schema-map", "main"])
    assert bad.exit_code == 1 and "takes NAME=NAME" in bad.output
    report = json.loads(run(app, ["sql", "import", str(a), str(b), "--json", "--strip-prefix", "RO_",
                                  "--schema-map", "main=PUBLIC"]).output)
    assert report["merge"]["matched_tables"] == 10 and report["graph"] == "sql-duckdb-snowflake-memory"

"""Context for an LLM session from a database-seeded graph: the data map, the lookups,
the MCP server, and the join columns and data types the importer records for them."""

import asyncio
import json
import os
import sys

import pytest
from okhelpers import T0, shop_duckdb
from test_sql_merge import SETTINGS, warehouse_copy
from typer.testing import CliRunner

from ontokit import data_mcp_server
from ontokit.cli import app
from ontokit.datacontext import DataContextError, DataModel
from ontokit.ir import store
from ontokit.ir.io.sql import extract_duckdb, import_snapshot, import_snapshots

run = CliRunner().invoke
SF, PG = "snowflake:ANALYTICS", "duckdb:memory"
GRAPH = "sql-duckdb-snowflake-memory"


@pytest.fixture
def source():
    return extract_duckdb(shop_duckdb(), captured_at=T0)


@pytest.fixture
def merged(source):
    g, _ = import_snapshots([source, warehouse_copy(source, declare=["orders"])], **SETTINGS)
    return g


@pytest.fixture
def model(merged):
    return DataModel(merged, prefer="snowflake")


# ------------------------------------------------- what the importer records for this


def test_relations_record_how_to_join_them_in_each_catalog(merged, source):
    orders = merged.resolve("duckdb:memory.main.orders")
    rel = next(r for r in merged.relations.values() if r.predicate == "customer_id" and r.sources == [orders.id])
    joins = {j.catalog: j for j in rel.joins}
    assert set(joins) == {PG, SF} and joins[PG].declared and joins[SF].declared
    (step,) = joins[PG].steps
    assert (step.left_table, step.left_columns, step.right_table, step.right_columns) == (
        "main.orders", ["customer_id"], "main.customers", ["id"])
    (step,) = joins[SF].steps   # the copy's own spelling
    assert (step.left_table, step.left_columns, step.right_table, step.right_columns) == (
        "PUBLIC.RO_ORDERS", ["CUSTOMER_ID"], "PUBLIC.CUSTOMERS", ["ID"])

    items = next(r for r in merged.relations.values() if r.predicate == "order_id")
    gained = {j.catalog: j for j in items.joins}[SF]   # declared only at the source
    assert not gained.declared and gained.steps[0].left_columns == ["ORDER_ID"]

    link = next(r for r in merged.relations.values() if r.predicate == "product_tags")
    first, second = {j.catalog: j for j in link.joins}[SF].steps   # through the join table
    assert (first.left_table, first.left_columns, first.right_table, first.right_columns) == (
        "PUBLIC.PRODUCTS", ["ID"], "PUBLIC.PRODUCT_TAGS", ["PRODUCT_ID"])
    assert (second.left_table, second.left_columns, second.right_table, second.right_columns) == (
        "PUBLIC.PRODUCT_TAGS", ["TAG_ID"], "PUBLIC.TAGS", ["ID"])

    alone, _ = import_snapshot(source)
    assert all(len(r.joins) == 1 and r.joins[0].declared for r in alone.relations.values() if r.kind == "references")


def test_attributes_record_where_they_are_stored_and_enums_their_values(merged):
    status = merged.resolve("duckdb:memory.main.orders.status")
    assert status.type.kind == "polytope" and status.type.categories == ["pending", "shipped", "cancelled"]
    rel = next(r for r in merged.relations.values() if r.kind == "has_attribute" and r.target == status.id)
    assert {(c.catalog, c.table, c.column, c.data_type) for c in rel.columns} == {
        (PG, "main.orders", "status", "ENUM('pending', 'shipped', 'cancelled')"),
        (SF, "PUBLIC.RO_ORDERS", "STATUS", "TEXT")}
    loaded = merged.resolve(f"{SF}.PUBLIC.CUSTOMERS._LOADED_AT")
    rel = next(r for r in merged.relations.values() if r.target == loaded.id)
    assert [c.catalog for c in rel.columns] == [SF]


def test_a_relation_is_not_gained_where_the_copy_lacks_its_columns(source):
    copy = warehouse_copy(source).model_dump(mode="json")
    items = next(t for t in copy["tables"] if t["name"] == "RO_ORDER_ITEMS")
    items["columns"] = [c for c in items["columns"] if c["name"] != "PRODUCT_ID"]
    g, report = import_snapshots([source, type(source).model_validate(copy)], **SETTINGS)
    assert report["merge"]["relations_gained"][SF] == 7
    assert report["merge"]["relations_missing_columns"] == {PG: 0, SF: 1}
    rel = next(r for r in g.relations.values() if r.predicate == "product_id")
    assert [j.catalog for j in rel.joins] == [PG]
    described = DataModel(g, prefer="snowflake").describe("order items")
    step = next(j for j in described["joins"] if j["to"] == "products")
    assert step["on"] == ["memory.main.order_items.product_id = memory.main.products.id"]
    assert step["note"] == "join columns are as named in duckdb:memory; snowflake:ANALYTICS lacks them"


# ------------------------------------------------------------------------ the map


def test_data_map_names_tables_columns_and_joins_as_the_preferred_catalog_does(model):
    text, info = model.data_map()
    assert info == {"detail": "columns with types", "tables": 10, "tables_shown": 10, "budget": 6000,
                    "estimated_tokens": info["estimated_tokens"], "prefer": SF}
    assert abs(info["estimated_tokens"] - len(text) / 4) <= 1
    assert "- duckdb:memory: 9 tables; declares 8 relations, enforces 8" in text
    assert "- snowflake:ANALYTICS: 10 tables; declares 3 relations, enforces 0" in text
    assert "Nothing here was checked against the data." in text
    assert "## orders: ANALYTICS.PUBLIC.RO_ORDERS" in text
    assert "STATUS (enum: pending | shipped | cancelled)" in text
    assert "LIFETIME_VALUE (NUMBER: Total paid, in USD)" in text and "ID (NUMBER, key)" in text
    assert ("-> customers on CUSTOMER_ID = ID (N:1) "
            "[enforced in duckdb:memory; declared in snowflake:ANALYTICS, not enforced]") in text
    assert "-> addresses on BILLING_ADDRESS_ID = ID (N:1, optional)" in text
    assert "-> tags via PRODUCT_TAGS (N:N) [enforced in duckdb:memory]" in text
    assert "-> employees on MANAGER_ID = ID (N:1, optional)" in text
    assert "Referenced by: customer profiles, orders" in text
    assert text.index("## orders:") < text.index("## daily sales:")   # most connected first
    assert "main.orders" not in text    # the other catalog's names stay out of the map

    other, info = DataModel(model.graph, prefer="duckdb").data_map()
    assert info["prefer"] == PG and "## orders: memory.main.orders" in other
    assert "-> customers on customer_id = id (N:1)" in other
    assert "## daily sales: ANALYTICS.PUBLIC.DAILY_SALES (only in snowflake:ANALYTICS)" in other


def test_data_map_drops_detail_to_fit_the_budget(model):
    size = {level: len(model.render(level)) // 4 + 1 for level in (3, 2, 1, 0)}   # estimated tokens
    assert size[3] > size[2] > size[1] > size[0]
    for level, name in model.LEVELS.items():
        text, info = model.data_map(size[level])       # just enough for this level
        assert info["detail"] == name and info["tables_shown"] == 10 and text == model.render(level)
        assert info["estimated_tokens"] <= size[level]
    names_only = model.render(2)
    assert "Columns: ID, DELIVERY_WINDOW, PLACED_AT, STATUS" in names_only and "enum:" not in names_only
    joins_only = model.render(1)
    assert "Columns:" not in joins_only and "-> customers on CUSTOMER_ID = ID" in joins_only
    assert "- orders: ANALYTICS.PUBLIC.RO_ORDERS" in model.render(0) and "->" not in model.render(0).split("## Tables")[1]

    # Too small even for the list of tables: the least connected are left out, and it says so.
    text, info = model.data_map(size[0] - 40)
    assert info["detail"] == "table list" and 0 < info["tables_shown"] < 10
    assert len(text) / 4 <= size[0] - 40
    assert "- orders: ANALYTICS.PUBLIC.RO_ORDERS" in text   # the most connected table survives
    assert f"... and {10 - info['tables_shown']} more tables, the least connected. Use `find`" in text


def test_prefer_and_graphs_that_are_not_from_a_database(merged, graph):
    assert DataModel(merged).prefer == SF           # default: the catalog with the most tables
    assert DataModel(merged, prefer=PG).prefer == PG
    with pytest.raises(DataContextError, match="names 0 of this graph's catalogs"):
        DataModel(merged, prefer="oracle")
    with pytest.raises(DataContextError, match="was not built from a database catalog"):
        DataModel(graph)


# --------------------------------------------------------------------- the lookups


def test_find(model):
    def top(query):
        return [(r["kind"], r["name"], r["table"].split(".")[-1]) for r in model.find(query, limit=3)]

    assert top("customer")[0] == ("table", "customers", "CUSTOMERS")
    assert top("customers") == top("customer")               # singular and plural are one word
    assert ("column", "EMAIL", "CUSTOMERS") in top("customer email")
    assert ("column", "EMAIL", "CUSTOMERS") in top("email")
    assert top("shipped") == [("column", "STATUS", "RO_ORDERS")]            # by an allowed value
    assert top("total paid")[0] == ("column", "LIFETIME_VALUE", "CUSTOMERS")  # by its definition
    assert top("order items")[0] == ("table", "order items", "RO_ORDER_ITEMS")
    assert model.find("zzzz") == [] and model.find("  ") == []
    hit = model.find("shipped")[0]
    assert hit["values"] == ["pending", "shipped", "cancelled"] and "definition" not in hit


def test_resolve_accepts_the_names_a_model_is_likely_to_use(model):
    orders = model.resolve("orders")
    for name in ("ANALYTICS.PUBLIC.RO_ORDERS", "public.ro_orders", "RO_ORDERS", "ro orders", "main.orders",
                 "snowflake:ANALYTICS.PUBLIC.RO_ORDERS", "memory.main.orders", orders.id, " Orders "):
        assert model.resolve(name) is orders, name
    assert model.resolve("order_items").label == "order items"
    with pytest.raises(DataContextError, match="no table 'order'. Closest: .*RO_ORDERS"):
        model.resolve("order")
    with pytest.raises(DataContextError, match="Use `find` to search"):
        model.resolve("zzzz")


def test_resolve_reports_an_ambiguous_name(source):
    """Unmatched catalogs leave two tables called `customers`; only a full name picks one."""
    g, _ = import_snapshots([source, warehouse_copy(source)])
    model = DataModel(g, prefer="snowflake")
    with pytest.raises(DataContextError, match="'customers' names 2 tables: ANALYTICS.PUBLIC.CUSTOMERS, "
                                               "memory.main.customers .only in duckdb:memory.. Give the full"):
        model.resolve("customers")
    assert model.resolve("PUBLIC.CUSTOMERS").tables == {SF: "ANALYTICS.PUBLIC.CUSTOMERS"}
    assert model.resolve("memory.main.customers").tables == {PG: "memory.main.customers"}


def test_describe(model):
    d = model.describe("orders")
    assert d["table"] == "ANALYTICS.PUBLIC.RO_ORDERS" and d["also_called"] == ["ro orders"]
    assert d["tables"] == {PG: "memory.main.orders", SF: "ANALYTICS.PUBLIC.RO_ORDERS"}
    columns = {c["name"]: c for c in d["columns"]}
    assert set(columns) == {"ID", "STATUS", "PLACED_AT", "DELIVERY_WINDOW"}   # key columns are under joins
    assert columns["ID"] == {"name": "ID", "type": "NUMBER", "key": True, "nullable": False,
                             "named_elsewhere": {PG: "id"}}
    assert columns["STATUS"]["values"] == ["pending", "shipped", "cancelled"] and columns["STATUS"]["type"] == "TEXT"
    out = [j for j in d["joins"] if j["direction"] == "this table holds the key"]
    assert [(j["to"], j["on"][0].split(" = ")[0].split(".")[-1]) for j in out] == [
        ("addresses", "BILLING_ADDRESS_ID"), ("addresses", "SHIPPING_ADDRESS_ID"), ("customers", "CUSTOMER_ID")]
    customer = out[2]
    assert customer["on"] == ["ANALYTICS.PUBLIC.RO_ORDERS.CUSTOMER_ID = ANALYTICS.PUBLIC.CUSTOMERS.ID"]
    assert customer["relationship"] == "many to one" and customer["optional"] is False
    assert customer["trust"] == "enforced in duckdb:memory; declared in snowflake:ANALYTICS, not enforced"
    (back,) = [j for j in d["joins"] if j["direction"] == "the other table holds the key"]
    assert back["to"] == "order items" and back["relationship"] == "one to many"
    assert back["on"] == ["ANALYTICS.PUBLIC.RO_ORDERS.ID = ANALYTICS.PUBLIC.RO_ORDER_ITEMS.ORDER_ID"]

    customers = model.describe("customers")
    assert customers["definition"] == "People who have placed at least one order"
    loaded = next(c for c in customers["columns"] if c["name"] == "_LOADED_AT")
    assert "named_elsewhere" not in loaded and loaded["type"] == "TIMESTAMP_NTZ"
    sales = DataModel(model.graph, prefer="duckdb").describe("daily sales")
    assert sales["table"].endswith("(only in snowflake:ANALYTICS)") and sales["columns"][0]["only_in"] == [SF]


def test_join_path(model):
    def ons(a, b):
        return [[c for s in p["steps"] for c in s["on"]] for p in model.join_path(a, b)["paths"]]

    # Two relations between the same tables are two different answers.
    both = model.join_path("orders", "addresses")
    assert [p["joins"] for p in both["paths"]] == [1, 1] and "2 different ways" in both["note"]
    assert sorted(o[0].split(" = ")[0].split(".")[-1] for o in ons("orders", "addresses")) == [
        "BILLING_ADDRESS_ID", "SHIPPING_ADDRESS_ID"]

    # Two joins, in the order to write them.
    (path,) = model.join_path("order items", "customers")["paths"]
    assert path["joins"] == 2 and [s["relationship"] for s in path["steps"]] == ["many to one", "many to one"]
    assert [c for s in path["steps"] for c in s["on"]] == [
        "ANALYTICS.PUBLIC.RO_ORDER_ITEMS.ORDER_ID = ANALYTICS.PUBLIC.RO_ORDERS.ID",
        "ANALYTICS.PUBLIC.RO_ORDERS.CUSTOMER_ID = ANALYTICS.PUBLIC.CUSTOMERS.ID"]
    assert not any("multiplies_rows" in s for s in path["steps"])

    # The other way round the same joins fan out.
    (back,) = model.join_path("customers", "order items")["paths"]
    assert [s["relationship"] for s in back["steps"]] == ["one to many", "one to many"]
    assert all(s["multiplies_rows"] for s in back["steps"])
    assert back["steps"][0]["on"] == ["ANALYTICS.PUBLIC.CUSTOMERS.ID = ANALYTICS.PUBLIC.RO_ORDERS.CUSTOMER_ID"]

    # Through a join table, in both directions.
    (link,) = model.join_path("products", "tags")["paths"]
    (step,) = link["steps"]
    assert step["via"] == "ANALYTICS.PUBLIC.PRODUCT_TAGS" and step["relationship"] == "many to many"
    assert step["on"] == ["ANALYTICS.PUBLIC.PRODUCTS.ID = ANALYTICS.PUBLIC.PRODUCT_TAGS.PRODUCT_ID",
                          "ANALYTICS.PUBLIC.PRODUCT_TAGS.TAG_ID = ANALYTICS.PUBLIC.TAGS.ID"]
    assert ons("tags", "products") == [["ANALYTICS.PUBLIC.TAGS.ID = ANALYTICS.PUBLIC.PRODUCT_TAGS.TAG_ID",
                                        "ANALYTICS.PUBLIC.PRODUCT_TAGS.PRODUCT_ID = ANALYTICS.PUBLIC.PRODUCTS.ID"]]
    assert model.join_path("tags", "customers")["paths"][0]["joins"] == 4   # tags-products-items-orders-customers

    # A table joined to itself, and tables no declared relation connects.
    loop = model.join_path("employees", "employees")
    assert loop["paths"][0]["steps"][0]["on"] == [
        "ANALYTICS.PUBLIC.EMPLOYEES.MANAGER_ID = ANALYTICS.PUBLIC.EMPLOYEES.ID"] and "alias" in loop["note"]
    none = model.join_path("audit log", "customers")
    assert none["paths"] == [] and "No chain of declared relations" in none["note"]
    assert model.join_path("orders", "orders")["paths"] == []


# --------------------------------------------------------------- MCP server and CLI


def call(server, tool, **arguments):
    result = asyncio.run(server.call_tool(tool, arguments))
    assert not result.is_error, result.content
    structured = result.structured_content
    if structured is None:
        text = result.content[0].text
        return json.loads(text) if text[:1] in "[{" else text
    return structured["result"] if set(structured) == {"result"} else structured


def test_mcp_server_tools(merged, source):
    store.save(merged)
    server = data_mcp_server.build_server(GRAPH, prefer="snowflake", budget=6000)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert set(tools) == {"data_map", "find", "describe", "join_path"}
    assert "CALL THIS FIRST" in tools["data_map"].description and "never row data" in tools["data_map"].description
    assert "instead of guessing key columns" in tools["join_path"].description

    assert call(server, "data_map").startswith("# Data map: sql-duckdb-snowflake-memory")
    assert call(server, "find", query="shipped")[0]["name"] == "STATUS"
    assert call(server, "describe", table="RO_ORDERS")["table"] == "ANALYTICS.PUBLIC.RO_ORDERS"
    assert len(call(server, "join_path", from_table="orders", to_table="addresses")["paths"]) == 2
    assert "no table 'nope'" in call(server, "describe", table="nope")["error"]   # a message, not a failure
    assert "no table" in call(server, "join_path", from_table="orders", to_table="nope")["error"]

    # A new import is served without restarting.
    assert "## orders: ANALYTICS.PUBLIC.RO_ORDERS" in call(server, "data_map")
    store.save(import_snapshots([source, warehouse_copy(source)], graph_name=GRAPH)[0])   # nothing matched
    assert "## ro orders: ANALYTICS.PUBLIC.RO_ORDERS" in call(server, "data_map")
    # If the graph stops fitting the server's settings, the tools say so and do not fail.
    store.save(import_snapshots([source], graph_name=GRAPH)[0])
    assert "The data map is unavailable: --prefer 'snowflake' names 0" in call(server, "data_map")
    assert "names 0 of this graph's catalogs" in call(server, "describe", table="orders")["error"]

    with pytest.raises(Exception, match="no stored graph"):
        data_mcp_server.build_server("missing")


def test_mcp_server_over_stdio_as_a_desktop_client_would_start_it(merged, data_dir):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    store.save(merged)

    async def session_log():
        params = StdioServerParameters(
            command=sys.executable, env={**os.environ, "ONTOKIT_DATA": str(data_dir)},
            args=["-m", "ontokit.cli", "context", "serve", "--graph", GRAPH, "--prefer", "snowflake"])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                tools = await session.list_tools()
                answer = await session.call_tool("join_path", {"from_table": "order items", "to_table": "customers"})
                return init.server_info.name, [t.name for t in tools.tools], answer.content[0].text

    name, tools, answer = asyncio.run(session_log())
    assert name == "data-map" and tools == ["data_map", "find", "describe", "join_path"]
    assert json.loads(answer)["paths"][0]["joins"] == 2


def test_cli_context_commands(merged, tmp_path):
    store.save(merged)
    out = run(app, ["context", "pack", "-g", GRAPH, "--prefer", "snowflake"])
    assert out.exit_code == 0 and out.output.startswith("# Data map:") and "## orders: ANALYTICS.PUBLIC.RO_ORDERS" in out.output
    target = tmp_path / "packs" / "map.md"
    budget = len(DataModel(merged).render(1)) // 4 + 1
    out = run(app, ["context", "pack", "-g", GRAPH, "--budget", str(budget), "-o", str(target)])
    assert out.exit_code == 0 and "10 of 10 tables, detail: joins only" in out.output and "names as in snowflake:ANALYTICS" in out.output
    assert target.read_text().startswith("# Data map:")

    assert json.loads(run(app, ["context", "find", "shipped", "-g", GRAPH]).output)[0]["name"] == "STATUS"
    assert json.loads(run(app, ["context", "describe", "orders", "-g", GRAPH]).output)["table"].endswith("RO_ORDERS")
    assert len(json.loads(run(app, ["context", "join", "orders", "addresses", "-g", GRAPH]).output)["paths"]) == 2

    config = json.loads(run(app, ["context", "desktop-config", "-g", GRAPH, "--prefer", "snowflake", "--name", "shop"]).output)
    entry = config["mcpServers"]["shop"]
    assert os.path.isabs(entry["command"]) and entry["command"].endswith("uv")
    assert entry["args"][:3] == ["run", "--quiet", "--no-sync"] and os.path.isabs(entry["args"][4])
    assert entry["args"][5:] == ["ontokit", "context", "serve", "--graph", GRAPH, "--budget", "6000", "--prefer", "snowflake"]
    assert os.path.isabs(entry["env"]["ONTOKIT_DATA"])   # the test's data directory is not the default

    for args, message in ((["context", "pack", "-g", "missing"], "no stored graph"),
                          (["context", "describe", "nope", "-g", GRAPH], "no table 'nope'"),
                          (["context", "pack", "-g", GRAPH, "--prefer", "oracle"], "names 0 of this graph's catalogs"),
                          (["context", "desktop-config", "-g", "missing"], "no stored graph"),
                          (["context", "serve", "-g", "missing"], "no stored graph")):
        result = run(app, args)
        assert result.exit_code == 1 and message in result.output, (args, result.output)

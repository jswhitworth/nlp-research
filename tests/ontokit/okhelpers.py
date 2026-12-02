"""Constants and small builders shared by the ontokit tests (imported as a plain module:
this directory is deliberately not a package, which would shadow `ontokit` itself)."""

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from ontokit.ir import Locus

FIXTURES = Path(__file__).parent / "fixtures"
WORDNET_FIXTURE = FIXTURES / "wordnet_feline.json"
T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
HAS_MODELS = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"))


def resid(layer=1, **kw) -> Locus:
    return Locus(site="resid_post", layer=layer, **kw)

# ----------------------------------------------------------------- a sample database

SQL_FIXTURE = FIXTURES / "sql_snapshot_shop.json"

#: A small shop schema, written in SQL that both DuckDB and Postgres accept. It holds one
#: of each case the importer distinguishes: plain and optional references, two references
#: to one table, a self-reference, a shared primary key, a pure join table, a join table
#: with a payload column, a table with no keys, and a view.
SHOP_DDL = [
    "CREATE TYPE order_status AS ENUM ('pending', 'shipped', 'cancelled')",
    "CREATE TABLE customers (id INTEGER PRIMARY KEY, email VARCHAR NOT NULL UNIQUE, name VARCHAR, "
    "is_active BOOLEAN NOT NULL, signup_date DATE, lifetime_value DECIMAL(10,2))",
    "COMMENT ON TABLE customers IS 'People who have placed at least one order'",
    "COMMENT ON COLUMN customers.lifetime_value IS 'Total paid, in USD'",
    "CREATE TABLE customer_profiles (customer_id INTEGER PRIMARY KEY REFERENCES customers(id), bio VARCHAR)",
    "CREATE TABLE addresses (id INTEGER PRIMARY KEY, city VARCHAR, postcode VARCHAR)",
    "CREATE TABLE employees (id INTEGER PRIMARY KEY, name VARCHAR, manager_id INTEGER REFERENCES employees(id))",
    "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), "
    "billing_address_id INTEGER REFERENCES addresses(id), shipping_address_id INTEGER REFERENCES addresses(id), "
    "status order_status NOT NULL, placed_at TIMESTAMP, delivery_window TIME)",
    "CREATE TABLE products (id INTEGER PRIMARY KEY, sku VARCHAR UNIQUE, price DECIMAL(10,2))",
    "CREATE TABLE tags (id INTEGER PRIMARY KEY, label VARCHAR)",
    "CREATE TABLE product_tags (product_id INTEGER REFERENCES products(id), tag_id INTEGER REFERENCES tags(id), "
    "PRIMARY KEY (product_id, tag_id))",
    "CREATE TABLE order_items (order_id INTEGER REFERENCES orders(id), product_id INTEGER REFERENCES products(id), "
    "quantity INTEGER NOT NULL, PRIMARY KEY (order_id, product_id))",
    "CREATE TABLE audit_log (happened_at TIMESTAMP, tenant_id INTEGER, payload JSON)",
    "CREATE VIEW active_customers AS SELECT id, email FROM customers WHERE is_active",
]


def shop_duckdb(path=":memory:"):
    import duckdb

    con = duckdb.connect(str(path))
    for statement in SHOP_DDL:
        con.execute(statement)
    return con


def shape(graph):
    """A graph's structure without ids, engine or database names: enough to compare the
    same schema imported from two engines."""
    name = lambda cid: graph.concepts[cid].aliases[0].value.split(".", 2)[2]  # noqa: E731
    concepts = {name(c.id): c.type.kind for c in graph.concepts.values()}
    relations = sorted((r.kind, name(r.sources[0]), name(r.target), r.predicate, r.cardinality, r.optional)
                       for r in graph.relations.values())
    return concepts, relations

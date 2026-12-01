"""Seed a concept graph from a relational database's catalog (plan §4.4 pipeline 6).

`extract` reads a catalog into a `SchemaSnapshot` (`snapshot`); `importer` turns a
snapshot into concepts and relations. Nothing here reads table rows.
"""

from .extract import (EXTRACTORS, ExtractError, extract_duckdb, extract_postgres, extract_snowflake,
                      planned_statements)
from .importer import SOURCE, import_snapshot
from .snapshot import Column, ForeignKey, Key, SchemaSnapshot, Table, TableRef, classify_type

__all__ = ["EXTRACTORS", "SOURCE", "Column", "ExtractError", "ForeignKey", "Key", "SchemaSnapshot",
           "Table", "TableRef", "classify_type", "extract_duckdb", "extract_postgres",
           "extract_snowflake", "import_snapshot", "planned_statements"]

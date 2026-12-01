"""Seed a concept graph from a relational database's catalog (plan §4.4 pipeline 6).

`catalog_reader` reads a catalog (it is one standard-library file that also runs on its
own); `extract` validates what it returns as a `SchemaSnapshot` (`snapshot`); `importer`
turns a snapshot into concepts and relations. Nothing here reads table rows.
"""

from .extract import (EXTRACTORS, ExtractError, extract_duckdb, extract_postgres, extract_snowflake,
                      planned_statements)
from .importer import SOURCE, import_snapshot, import_snapshots
from .catalog_reader import classify_type
from .snapshot import Column, ForeignKey, Key, SchemaSnapshot, Table, TableRef

__all__ = ["EXTRACTORS", "SOURCE", "Column", "ExtractError", "ForeignKey", "Key", "SchemaSnapshot",
           "Table", "TableRef", "classify_type", "extract_duckdb", "extract_postgres",
           "extract_snowflake", "import_snapshot", "import_snapshots", "planned_statements"]

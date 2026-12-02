"""Read a database catalog into a validated `SchemaSnapshot`.

The reading itself is in `catalog_reader.py`, a single standard-library file that also
runs on its own, so that someone asked for a snapshot does not need this project. These
wrappers add validation: what the reader returns as plain data is checked against the
snapshot model.

Each extractor takes an open DB-API connection (anything with `cursor()`, `execute`,
`description` and `fetchall`), so the caller owns drivers, credentials and sessions.
See `catalog_reader` for what each engine's statements were verified against.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from . import catalog_reader
from .catalog_reader import ExtractError, planned_statements
from .snapshot import SchemaSnapshot


def extract_duckdb(conn: Any, *, schemas: Sequence[str] | None = None,
                   captured_at: datetime | None = None) -> SchemaSnapshot:
    """The current DuckDB database. DuckDB enforces its keys."""
    return SchemaSnapshot.model_validate(
        catalog_reader.extract_duckdb(conn, schemas=schemas, captured_at=captured_at))


def extract_postgres(conn: Any, *, schemas: Sequence[str] | None = None,
                     captured_at: datetime | None = None) -> SchemaSnapshot:
    """The connection's current Postgres database (PostgreSQL 12 or later)."""
    return SchemaSnapshot.model_validate(
        catalog_reader.extract_postgres(conn, schemas=schemas, captured_at=captured_at))


def extract_snowflake(conn: Any, *, database: str | None = None, schemas: Sequence[str] | None = None,
                      captured_at: datetime | None = None) -> SchemaSnapshot:
    """One Snowflake database: `database`, or the session's current one. Not run against
    a live account; see `catalog_reader`."""
    return SchemaSnapshot.model_validate(
        catalog_reader.extract_snowflake(conn, database=database, schemas=schemas, captured_at=captured_at))


EXTRACTORS = {"duckdb": extract_duckdb, "postgres": extract_postgres, "snowflake": extract_snowflake}

__all__ = ["EXTRACTORS", "ExtractError", "extract_duckdb", "extract_postgres", "extract_snowflake",
           "planned_statements"]

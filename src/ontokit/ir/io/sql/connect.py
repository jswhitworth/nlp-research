"""Open a read-only connection for `ontokit sql snapshot`.

Credentials never pass through ontokit's arguments or files:

- **Postgres**: libpq's own sources (`PGHOST`, `PGDATABASE`, `PGSERVICE`, `~/.pgpass`,
  ...), or a connection string held in an environment variable named by `dsn_env`. The
  session is set read-only.
- **Snowflake**: a named entry in the connector's `connections.toml`, or its default
  connection. Use a role that has only the privileges you want read.
- **DuckDB**: a database file, opened read-only.

The drivers are optional extras, imported here and nowhere else.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class ConnectError(RuntimeError):
    pass


def connect(engine: str, *, dsn_env: str | None = None, connection: str | None = None,
            path: Path | None = None) -> Any:
    if engine == "duckdb":
        if path is None:
            raise ConnectError("duckdb needs --path to a database file")
        if not Path(path).exists():
            raise ConnectError(f"no DuckDB file at {path}")
        import duckdb

        return duckdb.connect(str(path), read_only=True)
    if engine == "postgres":
        try:
            import psycopg
        except ImportError:
            raise ConnectError("Postgres needs the postgres extra: uv sync --extra postgres") from None
        if dsn_env is not None and not os.environ.get(dsn_env):
            raise ConnectError(f"environment variable {dsn_env} is not set")
        conn = psycopg.connect(os.environ[dsn_env] if dsn_env else "")
        conn.read_only = True
        return conn
    if engine == "snowflake":
        try:
            import snowflake.connector
        except ImportError:
            raise ConnectError("Snowflake needs the snowflake extra: uv sync --extra snowflake") from None
        import warnings

        try:
            with warnings.catch_warnings():
                # The connector warns about a future default of its own on every connect.
                warnings.filterwarnings("ignore", category=FutureWarning, module=r"snowflake\.")
                return snowflake.connector.connect(**({"connection_name": connection} if connection else {}))
        except Exception as exc:  # noqa: BLE001 - the connector raises its own types
            which = f"the connection named {connection!r}" if connection else "a default connection"
            raise ConnectError(
                f"could not open {which}: {str(exc).strip()}\n"
                "Connections are defined in the Snowflake connector's own connections.toml "
                "(usually ~/.snowflake/connections.toml); see SNOWFLAKE-SNAPSHOT.md.") from None
    raise ConnectError(f"unknown engine {engine!r} (postgres, snowflake or duckdb)")

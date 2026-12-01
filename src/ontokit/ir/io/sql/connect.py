"""Opening a read-only connection for `ontokit sql snapshot`. The code is in
`catalog_reader.py`, which also runs on its own; this module keeps the import path."""

from .catalog_reader import ConnectError, connect

__all__ = ["ConnectError", "connect"]

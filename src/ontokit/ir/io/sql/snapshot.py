"""A database catalog as plain data: the only input the SQL importer reads.

An extractor (`extract.py`) writes a `SchemaSnapshot`; the importer (`importer.py`) turns
it into a concept graph. Keeping the two apart means that

- importing needs no database access and no credentials, so a graph can be rebuilt from
  the snapshot file alone (plan §2 principle 10);
- the snapshot is hashed and recorded as a `Dataset`, like any other input;
- a catalog from an engine with no extractor here can be written by hand.

A snapshot holds **catalog metadata only**: names, types, keys, constraints and comments.
It never holds row values. The one value-like field is `Column.enum_values`, the labels
of a declared enum type, which are part of the schema.

`enforced` on a key or foreign key means the engine guarantees that the constraint holds
for every row. It is false for a constraint that is only declared: every primary,
unique and foreign key on a standard Snowflake table, and a Postgres constraint that is
`NOT VALID` or `NOT ENFORCED`.

All of this is our design (*speculative*); nothing in the research corpus covers
relational schemas (plan §9).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, Field, model_validator

from ...schema import Record, canonical_json, sha256_hex

FORMAT_VERSION = 1

Engine = Literal["postgres", "snowflake", "duckdb"]
TableKind = Literal["table", "view"]
TypeClass = Literal["boolean", "number", "date", "timestamp", "time", "interval", "text",
                    "enum", "json", "binary", "uuid", "array", "spatial", "other"]

_TYPE_WORDS: dict[str, TypeClass] = {
    **dict.fromkeys(("boolean", "bool"), "boolean"),
    **dict.fromkeys(("smallint", "integer", "int", "int2", "int4", "int8", "bigint", "tinyint",
                     "byteint", "hugeint", "uhugeint", "utinyint", "usmallint", "uinteger",
                     "ubigint", "numeric", "decimal", "number", "real", "float", "float4",
                     "float8", "double", "money", "smallserial", "serial", "bigserial"), "number"),
    "date": "date",
    **dict.fromkeys(("time", "timetz"), "time"),
    "interval": "interval",
    **dict.fromkeys(("character", "varchar", "char", "nvarchar", "nchar", "text", "string",
                     "bpchar", "citext", "name"), "text"),
    **dict.fromkeys(("json", "jsonb", "variant", "object", "map", "struct"), "json"),
    **dict.fromkeys(("bytea", "binary", "varbinary", "blob"), "binary"),
    "uuid": "uuid",
    **dict.fromkeys(("array", "list"), "array"),
    **dict.fromkeys(("geography", "geometry", "point", "polygon", "line", "lseg", "box", "path",
                     "circle"), "spatial"),
}


def classify_type(data_type: str) -> TypeClass:
    """Coarse class of an engine's type name, e.g. `numeric(10,2)`, `TIMESTAMP_NTZ`,
    `character varying(255)`, `integer[]`. Unknown names are `other`."""
    t = data_type.strip().lower()
    if t.endswith("]"):
        return "array"
    word = re.split(r"[\s(]", t, maxsplit=1)[0]
    if word.startswith(("timestamp", "datetime")):
        return "timestamp"
    if word == "enum":
        return "enum"
    return _TYPE_WORDS.get(word, "other")


class Column(Record):
    name: str = Field(min_length=1)
    position: int = Field(ge=1)
    data_type: str = Field(min_length=1)
    #: Derived from `data_type` (or from `enum_values`) when omitted.
    type_class: TypeClass
    nullable: bool
    comment: str | None = None
    enum_values: list[str] | None = None
    #: Postgres table inheritance: the column comes from a parent table.
    inherited: bool = False

    @model_validator(mode="before")
    @classmethod
    def _classify(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("type_class") is None and data.get("data_type"):
            kind = "enum" if data.get("enum_values") else classify_type(data["data_type"])
            data = {**data, "type_class": kind}
        return data


class Key(Record):
    """A primary or unique key."""

    name: str | None = None
    columns: list[str] = Field(min_length=1)
    enforced: bool
    #: Snowflake's RELY: someone has asserted that the data complies.
    rely: bool | None = None


class ForeignKey(Record):
    """A declared reference to another table. `columns` and `ref_columns` are empty when
    the catalog names the two tables but not the columns (a Snowflake fallback)."""

    name: str | None = None
    columns: list[str] = Field(default_factory=list)
    #: None means the snapshot's own database.
    ref_database: str | None = None
    ref_schema: str = Field(min_length=1)
    ref_table: str = Field(min_length=1)
    ref_columns: list[str] = Field(default_factory=list)
    enforced: bool
    rely: bool | None = None

    @model_validator(mode="after")
    def _valid(self) -> "ForeignKey":
        if len(self.columns) != len(self.ref_columns):
            raise ValueError("a foreign key needs as many ref_columns as columns")
        if not self.columns and not self.name:
            raise ValueError("a foreign key without columns needs a name")
        return self


class TableRef(Record):
    schema_name: str = Field(min_length=1)
    name: str = Field(min_length=1)


class Table(Record):
    schema_name: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: TableKind = "table"
    comment: str | None = None
    columns: list[Column] = Field(default_factory=list)
    primary_key: Key | None = None
    unique_keys: list[Key] = Field(default_factory=list)
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    #: Postgres `INHERITS` parents (declared subtyping; partitions are not listed).
    inherits: list[TableRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self) -> "Table":
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.schema_name}.{self.name}: duplicate column names")
        known = set(names)
        keys = [*self.unique_keys, *self.foreign_keys] + ([self.primary_key] if self.primary_key else [])
        for key in keys:
            missing = [c for c in key.columns if c not in known]
            if missing:
                raise ValueError(f"{self.schema_name}.{self.name}: key {key.name or key.columns} "
                                 f"names unknown column(s) {missing}")
        return self

    @property
    def ref(self) -> tuple[str, str]:
        return (self.schema_name, self.name)

    def column(self, name: str) -> Column:
        return next(c for c in self.columns if c.name == name)


class SchemaSnapshot(Record):
    """One database's catalog at one moment."""

    format_version: Literal[1] = FORMAT_VERSION
    engine: Engine
    database: str = Field(min_length=1)
    captured_at: AwareDatetime
    #: What wrote the snapshot, e.g. "ontokit 0.1.0" or "hand-written".
    extractor: str = Field(min_length=1)
    #: Things the extractor could not read, in plain words.
    notes: list[str] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self) -> "SchemaSnapshot":
        refs = [t.ref for t in self.tables]
        if len(set(refs)) != len(refs):
            raise ValueError("duplicate tables in snapshot")
        return self

    def sha256(self) -> str:
        """Hash of the snapshot's content, independent of how the file is formatted."""
        return sha256_hex(canonical_json(self.model_dump(mode="json")))

    def dump(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.model_dump(mode="json"), indent=1, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> "SchemaSnapshot":
        return cls.model_validate_json(Path(path).read_text())

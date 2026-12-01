"""Registry of reproduction targets, loaded from `targets.yaml` (plan §6).

A target is a published result a module must reproduce within a tolerance before it
counts as done. Values come from the corpus (established); tolerances, phases and
hardware tiers are ours (speculative) and are marked provisional in the file.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

TARGETS_FILE = Path(__file__).parent / "targets.yaml"
_REF_RE = re.compile(r"^[a-z0-9][a-z0-9-]*#\d+$")


class MetricTarget(BaseModel):
    """One expected number, range or categorical outcome."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    value: float | None = None
    range: tuple[float, float] | None = None
    label: str | None = None
    tolerance: float | None = Field(default=None, ge=0)
    tolerance_kind: Literal["abs", "rel"] = "abs"
    comparison: Literal["equal", "at_least", "at_most"] = "equal"
    unit: str | None = None

    @model_validator(mode="after")
    def _valid(self) -> "MetricTarget":
        if sum(x is not None for x in (self.value, self.range, self.label)) != 1:
            raise ValueError(f"{self.name}: give exactly one of value, range or label")
        if self.label is None and self.tolerance is None:
            raise ValueError(f"{self.name}: a numeric target needs a tolerance")
        if self.label is not None and self.tolerance is not None:
            raise ValueError(f"{self.name}: a label target takes no tolerance")
        if self.range is not None and self.range[0] > self.range[1]:
            raise ValueError(f"{self.name}: range must be [lo, hi]")
        return self

    def bounds(self) -> tuple[float, float] | None:
        """The accepted interval for a measured value (None for label targets)."""
        if self.label is not None:
            return None
        lo, hi = self.range if self.range is not None else (self.value, self.value)
        slack = (lambda x: self.tolerance) if self.tolerance_kind == "abs" else (
            lambda x: abs(x) * self.tolerance)
        lo, hi = lo - slack(lo), hi + slack(hi)
        if self.comparison == "at_least":
            hi = float("inf")
        elif self.comparison == "at_most":
            lo = float("-inf")
        return lo, hi

    def accepts(self, measured: float | str) -> bool:
        if self.label is not None:
            return measured == self.label
        lo, hi = self.bounds()
        return lo <= float(measured) <= hi

    def expected(self) -> str:
        if self.label is not None:
            return self.label
        core = f"{self.range[0]:g}..{self.range[1]:g}" if self.range is not None else f"{self.value:g}"
        prefix = {"equal": "", "at_least": ">= ", "at_most": "<= "}[self.comparison]
        tol = f" ±{self.tolerance:g}" + ("" if self.tolerance_kind == "abs" else " rel")
        return f"{prefix}{core}{tol}" + (f" {self.unit}" if self.unit else "")


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    module: str
    phase: Literal["P1", "P2", "P3", "P4", "P5", "P6"]
    tier: Literal["T0", "T1", "T2", "T3"]
    dataset: str
    model: str | None = None
    refs: list[str] = Field(min_length=1)
    reference_code: str | None = None
    unreviewed_source: bool = False
    note: str | None = None
    metrics: list[MetricTarget] = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> "Target":
        for r in self.refs:
            if not _REF_RE.match(r):
                raise ValueError(f"{self.id}: {r!r} is not a corpus ref (<doc id>#<section>)")
        names = [m.name for m in self.metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.id}: duplicate metric names")
        return self


def load_targets(path: Path | None = None) -> list[Target]:
    data = yaml.safe_load((path or TARGETS_FILE).read_text())
    if data.get("schema") != 1:
        raise ValueError(f"unsupported targets schema {data.get('schema')!r}")
    targets = [Target.model_validate(t) for t in data["targets"]]
    ids = [t.id for t in targets]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate target ids: " + ", ".join(sorted({i for i in ids if ids.count(i) > 1})))
    return targets


@cache
def targets() -> tuple[Target, ...]:
    return tuple(load_targets())


def select(ids: list[str] | None = None, *, phase: str | None = None, module: str | None = None) -> list[Target]:
    known = {t.id: t for t in targets()}
    unknown = [i for i in ids or [] if i not in known]
    if unknown:
        raise KeyError(f"unknown target id(s): {', '.join(unknown)}")
    out = [known[i] for i in ids] if ids else list(known.values())
    if phase:
        out = [t for t in out if t.phase == phase]
    if module:
        out = [t for t in out if module in [m.strip() for m in t.module.split("/")]]
    return out

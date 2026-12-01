"""Benchmark runner. P0 is a stub: no target has an implementation yet, and the runner
says so per target rather than passing or silently skipping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from .registry import Target, select

#: target id -> function returning {metric name: measured value}. Later phases register here.
IMPLEMENTATIONS: dict[str, Callable[[Target], dict[str, float | str]]] = {}


def implements(target_id: str):
    def register(fn):
        IMPLEMENTATIONS[target_id] = fn
        return fn
    return register


@dataclass(frozen=True)
class TargetRun:
    target: Target
    status: Literal["not_implemented", "passed", "failed", "error"]
    measured: dict[str, float | str] = field(default_factory=dict)
    failures: tuple[str, ...] = ()
    detail: str = ""


def run_target(target: Target) -> TargetRun:
    fn = IMPLEMENTATIONS.get(target.id)
    if fn is None:
        return TargetRun(target, "not_implemented",
                         detail=f"no implementation yet (module {target.module}, due {target.phase})")
    try:
        measured = fn(target)
    except Exception as exc:  # noqa: BLE001 - one target's failure must not stop the run
        return TargetRun(target, "error", detail=f"{type(exc).__name__}: {exc}")
    failures = tuple(
        f"{m.name}: measured {measured.get(m.name, 'nothing')}, expected {m.expected()}"
        for m in target.metrics if m.name not in measured or not m.accepts(measured[m.name]))
    return TargetRun(target, "failed" if failures else "passed", measured=measured, failures=failures)


def run(ids: list[str] | None = None, *, phase: str | None = None) -> list[TargetRun]:
    return [run_target(t) for t in select(ids, phase=phase)]

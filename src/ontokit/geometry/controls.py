"""Null baselines (plan §4.5). P0: summarizing sampled nulls; shuffled labels."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..ir.schema import Baseline

DEFAULT_PROBS = (0.05, 0.5, 0.95, 0.99)


def baseline_from_samples(samples: Sequence[float] | np.ndarray, *, role: str = "null",
                          probs: Sequence[float] = DEFAULT_PROBS) -> Baseline:
    """Summarize draws from a null distribution as a `Baseline` (count, mean, sd and
    quantiles). Evidence is assessed against the tail quantile, not the mean
    (aristotelian-view#16-#20)."""
    a = np.asarray(samples, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("samples must be a non-empty 1-D sequence")
    return Baseline(
        role=role, k=int(a.size), mean=float(a.mean()), sd=float(a.std(ddof=1)) if a.size > 1 else 0.0,
        quantiles={f"{p:g}": float(np.quantile(a, p)) for p in probs},
    )


def shuffled_labels(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random relabelling that keeps the class sizes: the control task of assigning
    labels independently of the representation (brittle-minds#14; plan §4.5)."""
    return rng.permutation(labels)

"""Assessing evidence: a versioned rule turns a stored result into a status.

`Evidence` records hold results. Nothing in a record says whether the claim holds; that
is computed here, so a writer cannot declare a level and the rule can be tightened later
without rewriting the ledger (re-run `assess` under the new `RULE_VERSION`).

The rule (version `p0.1`, our design, *speculative*; the levels themselves follow plan
§4.6 and locate-steer-improve#40):

1. L0 (proposed) is always `supported`: a proposal claims nothing testable.
2. For every `null` baseline take a threshold: the tail quantile at the record's
   `ci_level` if the baseline is a sampled distribution that has it (0.95 for
   higher-is-better, 0.05 otherwise), else its point `value`, else its `mean`.
   Using the quantile, not the mean, is the calibration the corpus asks for
   (aristotelian-view#16-#20).
3. If the point estimate fails to beat any threshold: `refuted` (the test did not beat
   its controls; this is a finding, e.g. hierarchical-concepts#21).
4. If it beats all of them but a confidence interval is given and its near end does not:
   `inconclusive`.
5. L4 only: off-target KL above the spec's veto makes the result `refuted`
   (side effects must stay bounded).
6. Otherwise `supported`.

`ceiling` and `contrast` baselines never decide the status; they are for reporting.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from .schema import Baseline, Evidence, EvidenceLevel

RULE_VERSION = "p0.1"

Status = Literal["supported", "refuted", "inconclusive"]
RungStatus = Literal["supported", "refuted", "inconclusive", "mixed", "untested"]


def null_threshold(b: Baseline, *, higher_is_better: bool, ci_level: float) -> tuple[float, str]:
    """The value a result must beat for this null, and which statistic it came from."""
    if b.quantiles:
        want = ci_level if higher_is_better else 1.0 - ci_level
        for key, v in b.quantiles.items():
            if abs(float(key) - want) < 1e-9:
                return v, f"q{key}"
    if b.value is not None:
        return b.value, "value"
    if b.mean is not None:
        return b.mean, "mean"
    # Only off-tail quantiles were recorded: use the most conservative one.
    vals = list(b.quantiles.values())
    return (max(vals) if higher_is_better else min(vals)), "extreme-quantile"


def assess(e: Evidence) -> Status:
    """Status of one evidence record under `RULE_VERSION`."""
    if e.level == EvidenceLevel.L0_PROPOSED:
        return "supported"

    def beats(x: float, threshold: float) -> bool:
        return x > threshold if e.higher_is_better else x < threshold

    thresholds = [null_threshold(b, higher_is_better=e.higher_is_better, ci_level=e.ci_level)[0]
                  for b in e.baselines.values() if b.role == "null"]
    if not all(beats(e.value, t) for t in thresholds):
        return "refuted"
    if e.level == EvidenceLevel.L4_CAUSAL_TARGETING:
        if e.secondary["off_target_kl"] > e.intervention.kl_veto:  # both required by the schema
            return "refuted"
    if e.ci is not None:
        near = e.ci[0] if e.higher_is_better else e.ci[1]
        if not all(beats(near, t) for t in thresholds):
            return "inconclusive"
    return "supported"


def profile(evidence: Iterable[Evidence]) -> dict[EvidenceLevel, RungStatus]:
    """Per-rung status over a set of evidence records (typically all those about one
    subject). Rungs are independent: L3 can be `supported` while L2 is `refuted` or
    `untested`. `mixed` means supporting and refuting results coexist on a rung."""
    seen: dict[EvidenceLevel, set[Status]] = {lvl: set() for lvl in EvidenceLevel}
    for e in evidence:
        seen[e.level].add(assess(e))
    out: dict[EvidenceLevel, RungStatus] = {}
    for lvl, statuses in seen.items():
        if not statuses:
            out[lvl] = "untested"
        elif {"supported", "refuted"} <= statuses:
            out[lvl] = "mixed"
        elif "supported" in statuses:
            out[lvl] = "supported"
        elif "refuted" in statuses:
            out[lvl] = "refuted"
        else:
            out[lvl] = "inconclusive"
    return out


def format_profile(p: dict[EvidenceLevel, RungStatus]) -> str:
    """One line, e.g. `L0 supported · L1 refuted · L2 untested · ...`."""
    return " · ".join(f"L{int(lvl)} {status}" for lvl, status in sorted(p.items()))

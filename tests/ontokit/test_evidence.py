"""The versioned rule that turns evidence into a status, and the per-rung profile."""

import pytest

from ontokit.ir import (Baseline, Evidence, EvidenceLevel, InterventionSpec, ModelRef, Scope,
                        VectorRef, assess, format_profile, make_id, profile)
from ontokit.ir.evidence import null_threshold

from okhelpers import T0, resid

C1, D1 = make_id("concept", 1), make_id("dataset", 1)
VEC = VectorRef(key="v_" + "0" * 16, shape=(8,), dtype="float32", sha256="ab" * 32)
NULL = Baseline(k=200, mean=0.50, sd=0.05, quantiles={"0.05": 0.42, "0.95": 0.60})


def ev(value, *, level=EvidenceLevel.L1_DECODABLE, baselines=None, **kw):
    return Evidence(id=make_id("evidence", value, int(level), sorted(kw), sorted(baselines or {})),
                    subjects=[C1], claim="c", test="t", level=level, metric="m", value=value,
                    baselines=baselines if baselines is not None else {"shuffled_labels": NULL},
                    seed=0, dataset_id=D1, scope=Scope(models=[ModelRef(id="m", revision="r1")]),
                    recorded_at=T0, **kw)


def test_result_must_beat_the_null_tail_quantile_not_its_mean():
    assert assess(ev(0.55)) == "refuted"       # above the null mean (0.50), below its q95 (0.60)
    assert assess(ev(0.65)) == "supported"
    assert null_threshold(NULL, higher_is_better=True, ci_level=0.95) == (0.60, "q0.95")


def test_confidence_interval_overlapping_the_null_is_inconclusive():
    assert assess(ev(0.65, ci=(0.58, 0.72))) == "inconclusive"
    assert assess(ev(0.65, ci=(0.61, 0.72))) == "supported"


def test_lower_is_better_uses_the_other_tail():
    assert assess(ev(0.45, higher_is_better=False)) == "refuted"     # q05 is 0.42
    assert assess(ev(0.40, higher_is_better=False)) == "supported"
    assert assess(ev(0.40, higher_is_better=False, ci=(0.35, 0.44))) == "inconclusive"


def test_point_baselines_and_every_null_must_be_beaten():
    b = {"random_matched": Baseline(value=0.10), "influence_topk": Baseline(value=0.70)}
    assert assess(ev(0.60, baselines=b)) == "refuted"
    assert assess(ev(0.80, baselines=b)) == "supported"
    # ceilings and contrasts never decide the status
    b = {"n": Baseline(value=0.10), "self_swap": Baseline(role="ceiling", value=0.99),
         "by_similarity": Baseline(role="contrast", value=0.95)}
    assert assess(ev(0.41, baselines=b)) == "supported"


def test_a_writer_cannot_declare_a_level():
    """An L4 record whose value loses to its controls is refuted, whatever it claims."""
    spec = InterventionSpec(locus=resid(), operator="add", vector=VEC, multipliers=[1.0], kl_veto=0.5)
    b = {"random_matched": Baseline(value=0.10), "influence_topk": Baseline(value=0.70)}
    kw = dict(level=EvidenceLevel.L4_CAUSAL_TARGETING, baselines=b, intervention=spec)
    assert assess(ev(0.30, secondary={"off_target_kl": 0.1}, **kw)) == "refuted"
    assert assess(ev(0.90, secondary={"off_target_kl": 0.1}, **kw)) == "supported"
    assert assess(ev(0.90, secondary={"off_target_kl": 0.9}, **kw)) == "refuted"  # side effects over the veto


def test_l0_is_a_proposal():
    e = Evidence(id=make_id("evidence", "l0"), subjects=[C1], claim="c", test="label", metric="none",
                 level=EvidenceLevel.L0_PROPOSED, value=0.0, recorded_at=T0)
    assert assess(e) == "supported"


def test_profile_keeps_rungs_independent():
    """Causal without structured: the profile must show both, not one number."""
    spec = InterventionSpec(locus=resid(), operator="ablate_mean")
    l2 = ev(0.50, level=EvidenceLevel.L2_STRUCTURED)
    l3 = ev(0.90, level=EvidenceLevel.L3_CAUSAL_SUPPRESSION, intervention=spec,
            baselines={"random_matched": Baseline(value=0.2)})
    p = profile([l2, l3])
    assert p[EvidenceLevel.L2_STRUCTURED] == "refuted"
    assert p[EvidenceLevel.L3_CAUSAL_SUPPRESSION] == "supported"
    assert p[EvidenceLevel.L1_DECODABLE] == "untested"
    assert set(p) == set(EvidenceLevel)
    assert format_profile(p).startswith("L0 untested · L1 untested · L2 refuted · L3 supported")


@pytest.mark.parametrize("values, expected", [
    ([0.65, 0.70], "supported"), ([0.40, 0.45], "refuted"), ([0.65, 0.40], "mixed"),
    ([], "untested"),
])
def test_profile_aggregates_within_a_rung(values, expected):
    assert profile([ev(v) for v in values])[EvidenceLevel.L1_DECODABLE] == expected


def test_profile_inconclusive_only():
    assert profile([ev(0.65, ci=(0.5, 0.7))])[EvidenceLevel.L1_DECODABLE] == "inconclusive"

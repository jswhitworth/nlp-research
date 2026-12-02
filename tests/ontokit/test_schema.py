"""Validation rules of the IR records."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from ontokit.ir import (PROVISIONAL_MODELS, SCHEMA_VERSION, Assertion, Baseline, Concept, ConceptExpr, Dataset,
                        Evidence, EvidenceLevel, Grounding, HierarchyNodeType, InterventionSpec,
                        LinearMap, Locus, ManifoldType, ModelLocus, ModelRef, Relation, Scope,
                        TransferMap, VectorRef, make_id)

from okhelpers import T0, resid

SHA = "ab" * 32
VEC = VectorRef(key="v_" + "0" * 16, shape=(8,), dtype="float32", sha256=SHA)
C1, C2, C3 = (make_id("concept", i) for i in range(3))
G1 = make_id("grounding", 1)
D1 = make_id("dataset", 1)
MODEL = ModelRef(id="m", revision="abc123")
NULL = {"shuffled_labels": Baseline(k=200, mean=0.5, sd=0.05, quantiles={"0.95": 0.6})}


def evidence(level, **kw):
    base = dict(id=make_id("evidence", level, sorted(kw)), subjects=[C1], claim="c", test="t",
                level=level, metric="acc", value=0.9, recorded_at=T0)
    if level >= 1:
        base |= dict(baselines=NULL, seed=0, dataset_id=D1, scope=Scope(models=[MODEL]))
    return Evidence(**{**base, **kw})


def spec(**kw):
    return InterventionSpec(**{**dict(locus=resid(), operator="ablate_mean"), **kw})


# ---------------------------------------------------------------------------- ids


def test_make_id_is_deterministic_and_opaque():
    a = make_id("concept", "wordnet-3.0", "dog.n.01")
    assert a == make_id("concept", "wordnet-3.0", "dog.n.01")
    assert a != make_id("concept", "wordnet-3.0", "cat.n.01")
    assert a.startswith("c_") and len(a) == 18 and "dog" not in a


def test_ids_are_checked_by_kind():
    with pytest.raises(ValidationError, match="not a concept id"):
        Concept(id="wn30:dog.n.01", type=HierarchyNodeType(), source="x")
    with pytest.raises(ValidationError, match="not a concept id"):
        Concept(id=G1, type=HierarchyNodeType(), source="x")


def test_records_are_frozen_and_reject_unknown_fields():
    c = Concept(id=C1, type=HierarchyNodeType(), source="x")
    with pytest.raises(ValidationError):
        c.source = "y"
    with pytest.raises(ValidationError, match="Extra inputs"):
        Concept(id=C1, type=HierarchyNodeType(), source="x", evidence=[])


@pytest.mark.parametrize("revision", ["", "main", "MAIN", "latest", "head", " master "])
def test_model_revision_must_be_pinned(revision):
    with pytest.raises(ValidationError, match="pinned"):
        ModelRef(id="google/gemma-2-2b", revision=revision)


def test_concept_type_is_a_discriminated_union():
    c = Concept.model_validate({"id": C1, "source": "x", "type": {"kind": "manifold", "metric": "circular"}})
    assert isinstance(c.type, ManifoldType)
    with pytest.raises(ValidationError):
        Concept.model_validate({"id": C1, "source": "x", "type": {"kind": "manifold"}})  # metric required
    with pytest.raises(ValidationError):
        Concept.model_validate({"id": C1, "source": "x", "type": {"kind": "manifold", "metric": "euclid"}})


# -------------------------------------------------------------------------- locus


def test_locus_rules():
    assert Locus(site="attn_z", layer=3, head=2).key() == "attn_z.l3.h2.tlast"
    assert Locus(site="logits", token_position=-1).key() == "logits.l-.t-1"
    assert Locus(site="resid_post", layer=(2, 5), basis="sae:gemma-scope").key() == "resid_post.l2-5.tlast@sae:gemma-scope"
    for bad in (dict(site="attn_z", layer=3),                 # head required
                dict(site="resid_post", layer=3, head=0),     # head forbidden
                dict(site="resid_post"),                      # layer required
                dict(site="logits", layer=1),                 # layer forbidden
                dict(site="resid_post", layer=(5, 2)),        # bad range
                dict(site="resid_post", layer=-1),
                dict(site="resid_post", layer=1, basis="pca")):
        with pytest.raises(ValidationError):
            Locus(**bad)


def test_locus_layer_range_survives_json():
    locus = Locus(site="resid_post", layer=(2, 5))
    assert Locus.model_validate_json(locus.model_dump_json()) == locus


# ---------------------------------------------------------------------- grounding


def test_grounding_needs_some_geometry_and_matching_widths():
    kw = dict(id=G1, concept_id=C1, model=MODEL, locus=resid())
    with pytest.raises(ValidationError, match="at least one of"):
        Grounding(**kw)
    wide = VectorRef(key="v_" + "1" * 16, shape=(16,), dtype="float32", sha256=SHA)
    with pytest.raises(ValidationError, match="same width"):
        Grounding(**kw, measure=VEC, intervene=wide)
    g = Grounding(**kw, measure=VEC)
    assert g.intervene is None  # measurement and intervention are separate claims


# ----------------------------------------------------------------------- relation


def test_relation_rules():
    rid = make_id("relation", 1)
    ok = Relation(id=rid, kind="is_a", sources=[C1], target=C2, source="x")
    assert ok.sources == [C1]
    cases = [
        (dict(kind="is_a", sources=[C1, C2], target=C3), "exactly one source"),
        (dict(kind="is_a", sources=[C1], target=C1), "itself"),
        (dict(kind="lattice_meet", sources=[C1], target=C3), "at least two"),
        (dict(kind="lattice_join", sources=[C1, C1], target=C3), "distinct"),
        (dict(kind="linear_map", sources=[C1], target=C2), "linear_map is required"),
        (dict(kind="is_a", sources=[C1], target=C2, linear_map=LinearMap(W=VEC)), "forbidden"),
        (dict(kind="coactivation", sources=[C1], target=C2), "needs a weight"),
        (dict(kind="is_a", sources=[C1], target=C2, realized_by=[C3]), "not a grounding id"),
    ]
    for kw, message in cases:
        with pytest.raises(ValidationError, match=message):
            Relation(id=rid, source="x", **kw)
    assert Relation(id=rid, kind="lattice_meet", sources=[C1, C2], target=C3, source="x")
    assert Relation(id=rid, kind="linear_map", sources=[C1], target=C2, linear_map=LinearMap(W=VEC), source="x")


def test_domain_relations_and_untyped_concepts():
    """Schema 0.2.0: what a concept seeded from a database needs."""
    rid = make_id("relation", 2)
    ref = Relation(id=rid, kind="references", sources=[C1], target=C2, predicate="customer_id",
                   cardinality="many_to_one", optional=False, source="x")
    assert (ref.predicate, ref.cardinality, ref.optional) == ("customer_id", "many_to_one", False)
    assert Relation(id=rid, kind="references", sources=[C1], target=C1, predicate="manager_id", source="x")
    assert Relation(id=rid, kind="has_attribute", sources=[C1], target=C2, cardinality="one_to_one", source="x")
    cases = [
        (dict(kind="references", sources=[C1], target=C2), "predicate is required"),
        (dict(kind="has_attribute", sources=[C1], target=C2, predicate="p"), "forbidden elsewhere"),
        (dict(kind="is_a", sources=[C1], target=C2, predicate="p"), "forbidden elsewhere"),
        (dict(kind="has_attribute", sources=[C1], target=C1), "itself"),
        (dict(kind="is_a", sources=[C1], target=C2, cardinality="one_to_one"), "apply only to"),
        (dict(kind="part_of", sources=[C1], target=C2, optional=True), "apply only to"),
        (dict(kind="references", sources=[C1], target=C2, predicate="p", cardinality="some"), "Input should be"),
    ]
    for kw, message in cases:
        with pytest.raises(ValidationError, match=message):
            Relation(id=rid, source="x", **kw)
    untyped = Concept(id=C1, type={"kind": "untyped"}, source="x")
    assert untyped.type.kind == "untyped"


def test_physical_joins_and_categories():
    """Schema 0.3.0: how a relation is joined in a catalog, and an enum's values."""
    assert SCHEMA_VERSION == "0.3.0"
    rid = make_id("relation", 3)
    step = dict(left_table="public.orders", left_columns=["customer_id"],
                right_table="public.customers", right_columns=["id"])
    join = dict(catalog="postgres:shop", steps=[step], declared=True)
    ref = Relation(id=rid, kind="references", sources=[C1], target=C2, predicate="customer_id",
                   joins=[join, {**join, "catalog": "snowflake:ANALYTICS", "declared": False}], source="x")
    assert ref.joins[0].steps[0].right_columns == ["id"] and not ref.joins[1].declared
    cases = [
        (dict(kind="is_a", sources=[C1], target=C2, joins=[join]), "joins apply only"),
        (dict(kind="references", sources=[C1], target=C2, predicate="p", joins=[join, join]), "one join per catalog"),
        (dict(kind="references", sources=[C1], target=C2, predicate="p",
              joins=[{**join, "steps": [{**step, "right_columns": ["a", "b"]}]}]), "as many right_columns"),
        (dict(kind="references", sources=[C1], target=C2, predicate="p", joins=[{**join, "steps": []}]), "at least 1"),
        (dict(kind="references", sources=[C1], target=C2, predicate="p", joins=[{**join, "catalog": "shop"}]), "pattern"),
    ]
    for kw, message in cases:
        with pytest.raises(ValidationError, match=message):
            Relation(id=rid, source="x", **kw)
    column = dict(catalog="postgres:shop", table="public.orders", column="status", data_type="order_status", nullable=False)
    attr = Relation(id=rid, kind="has_attribute", sources=[C1], target=C2, columns=[column], source="x")
    assert attr.columns[0].data_type == "order_status"
    for kw, message in ((dict(kind="references", sources=[C1], target=C2, predicate="p", columns=[column]), "columns apply only"),
                        (dict(kind="has_attribute", sources=[C1], target=C2, columns=[column, column]), "one column per catalog")):
        with pytest.raises(ValidationError, match=message):
            Relation(id=rid, source="x", **kw)
    status = Concept(id=C1, type={"kind": "polytope", "categories": ["pending", "shipped"]}, source="x")
    assert status.type.categories == ["pending", "shipped"]


# ----------------------------------------------------------------------- evidence


def test_l0_evidence_needs_nothing_else():
    assert evidence(EvidenceLevel.L0_PROPOSED).baselines == {}


@pytest.mark.parametrize("drop, message", [
    (dict(baselines={}), "null baseline"),
    (dict(baselines={"ceiling": Baseline(role="ceiling", value=1.0)}), "null baseline"),
    (dict(seed=None), "seed"),
    (dict(dataset_id=None), "dataset_id"),
    (dict(scope=None), "scope"),
    (dict(scope=Scope()), "scope"),
])
def test_l1_evidence_requires_baselines_seed_dataset_and_scope(drop, message):
    with pytest.raises(ValidationError, match=message):
        evidence(EvidenceLevel.L1_DECODABLE, **drop)
    assert evidence(EvidenceLevel.L1_DECODABLE)


def test_l3_and_above_require_an_intervention_spec():
    random_matched = {**NULL, "random_matched": Baseline(value=0.1)}
    for level in (3, 4, 5, 6):
        with pytest.raises(ValidationError, match="intervention"):
            evidence(EvidenceLevel(level), baselines=random_matched)
    with pytest.raises(ValidationError, match="random_matched"):
        evidence(EvidenceLevel.L3_CAUSAL_SUPPRESSION, intervention=spec())
    assert evidence(EvidenceLevel.L3_CAUSAL_SUPPRESSION, intervention=spec(), baselines=random_matched)
    assert evidence(EvidenceLevel.L2_STRUCTURED).intervention is None  # not needed below L3


def test_l4_requires_topk_baseline_kl_veto_and_reported_kl():
    b = {"random_matched": Baseline(value=0.1), "influence_topk": Baseline(value=0.2)}
    steer = dict(operator="add", vector=VEC, multipliers=[1.0, 2.0])
    full = dict(baselines=b, intervention=spec(**steer, kl_veto=0.5), secondary={"off_target_kl": 0.1})
    assert evidence(EvidenceLevel.L4_CAUSAL_TARGETING, **full)
    for change, message in [
        (dict(baselines={"random_matched": Baseline(value=0.1)}), "influence_topk"),
        (dict(intervention=spec(**steer)), "kl_veto"),
        (dict(secondary={}), "off_target_kl"),
    ]:
        with pytest.raises(ValidationError, match=message):
            evidence(EvidenceLevel.L4_CAUSAL_TARGETING, **{**full, **change})


def test_l5_requires_conditions_and_l6_requires_swap_baselines():
    with pytest.raises(ValidationError, match="two conditions"):
        evidence(EvidenceLevel.L5_ROBUST, intervention=spec(), conditions=["random_tokens"])
    assert evidence(EvidenceLevel.L5_ROBUST, intervention=spec(), conditions=["random_tokens", "seed=1"])
    swap = {"self_swap": Baseline(role="ceiling", value=0.55), "random_rotation": Baseline(value=0.01),
            "shuffled_rotation": Baseline(value=0.02)}
    assert evidence(EvidenceLevel.L6_TRANSFERABLE, intervention=spec(operator="patch"), baselines=swap)
    with pytest.raises(ValidationError, match="self_swap"):  # ceiling must be a ceiling, not a null
        evidence(EvidenceLevel.L6_TRANSFERABLE, intervention=spec(operator="patch"),
                 baselines={**swap, "self_swap": Baseline(value=0.55)})
    with pytest.raises(ValidationError, match="shuffled_rotation"):
        evidence(EvidenceLevel.L6_TRANSFERABLE, intervention=spec(operator="patch"),
                 baselines={k: v for k, v in swap.items() if k != "shuffled_rotation"})


def test_evidence_misc_rules():
    with pytest.raises(ValidationError, match="judge_model"):
        evidence(EvidenceLevel.L0_PROPOSED, metric_source="llm_judge")
    with pytest.raises(ValidationError, match="corpus ref"):
        evidence(EvidenceLevel.L0_PROPOSED, refs=["Park et al. 2024"])
    assert evidence(EvidenceLevel.L0_PROPOSED, refs=["lrh-geometry#17"])
    with pytest.raises(ValidationError, match="ci must be"):
        evidence(EvidenceLevel.L0_PROPOSED, ci=(0.95, 0.99))
    with pytest.raises(ValidationError, match="not a record id"):
        evidence(EvidenceLevel.L0_PROPOSED, subjects=["dog.n.01"])
    with pytest.raises(ValidationError):  # naive timestamp
        evidence(EvidenceLevel.L0_PROPOSED, recorded_at=datetime(2026, 1, 1))
    assert not hasattr(evidence(EvidenceLevel.L1_DECODABLE), "outcome")  # verdicts are computed


def test_baseline_rules():
    with pytest.raises(ValidationError, match="needs a value"):
        Baseline()
    with pytest.raises(ValidationError, match="record k"):
        Baseline(mean=0.5, quantiles={"0.95": 0.6})
    with pytest.raises(ValidationError, match="probability"):
        Baseline(k=10, quantiles={"95": 0.6})


def test_intervention_spec_rules():
    for kw, message in [
        (dict(operator="add"), "needs a vector"),
        (dict(operator="add", vector=VEC), "multiplier"),
        (dict(operator="project_out"), "needs a vector"),
        (dict(operator="patch", locus=Locus(site="logits")), "needs a layer"),
        (dict(operator="patch", kl_veto=0.0), "greater than 0"),
    ]:
        with pytest.raises(ValidationError, match=message):
            spec(**kw)
    assert spec(operator="caa", vector=VEC, multipliers=[4.0], locus=resid((8, 12)), attention="frozen")


# ----------------------------------------------------------- provisional records


def test_dataset_rules():
    kw = dict(id=D1, name="d", sha256=SHA, n_items=3, source="s")
    assert Dataset(**kw)
    with pytest.raises(ValidationError, match="generator_model"):
        Dataset(**kw, llm_generated=True)
    with pytest.raises(ValidationError, match="sha256"):
        Dataset(**{**kw, "sha256": "abc"})


def test_transfer_map_rules():
    ml = ModelLocus(model=MODEL, locus=resid())
    kw = dict(id=make_id("transfer_map", 1), source=ml, kind="procrustes_scale", rotation=VEC, fit_on=D1)
    with pytest.raises(ValidationError, match="n_components"):
        TransferMap(**kw, target="hub")
    t = TransferMap(**kw, target=ml, transfer_acc=0.41, self_swap_acc=0.55)
    assert t.retention == pytest.approx(0.41 / 0.55)
    assert TransferMap(**kw, target="hub", n_components=256).retention is None
    with pytest.raises(ValidationError):
        TransferMap(**kw, target=ml, scale=0)


def test_assertion_rules():
    kw = dict(id=make_id("assertion", 1), holder="sally", modality="B", content=ConceptExpr(predicate=C1),
              valid_from=T0, recorded_at=T0, source="dialogue#3")
    assert Assertion(**kw, valid_to=T0 + timedelta(hours=1))
    assert Assertion(**{**kw, "valid_from": 2, "valid_to": 5}).valid_from == 2  # dialogue turns
    for change, message in [
        (dict(valid_to=T0), "after valid_from"),
        (dict(valid_to=7), "both"),
        (dict(modality="fact"), "held by 'world'"),
        (dict(superseded_by=make_id("assertion", 1)), "itself"),
        (dict(confidence=1.5), "less than or equal to 1"),
        (dict(recorded_at=datetime(2026, 1, 1)), "timezone"),
        (dict(valid_from=datetime(2026, 1, 1)), "timezone"),
    ]:
        with pytest.raises(ValidationError, match=message):
            Assertion(**{**kw, **change})
    assert Assertion(**{**kw, "holder": "world", "modality": "fact"})
    other_zone = T0.astimezone(timezone(timedelta(hours=-5)))
    assert Assertion(**{**kw, "recorded_at": other_zone}).recorded_at == T0


def test_provisional_models_are_marked():
    assert {m.__name__ for m in PROVISIONAL_MODELS} == {
        "SubspaceRef", "ManifoldChart", "TransferMap", "ConceptExpr", "Assertion"}
    assert all(m.PROVISIONAL and "PROVISIONAL" in m.__doc__ for m in PROVISIONAL_MODELS)

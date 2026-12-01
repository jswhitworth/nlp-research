"""ConceptGraph: adding records, reference checks, evidence lookup, bitemporal queries."""

from datetime import timedelta

import numpy as np
import pytest
from okhelpers import T0, resid

from ontokit.ir import (Assertion, Baseline, Concept, ConceptExpr, ConceptGraph, Evidence,
                        EvidenceLevel, GraphError, Grounding, HierarchyNodeType, ModelRef,
                        Relation, Scope, array_sha256, make_id, vector_ref)
from ontokit.ir.datasets import dataset_from_items


def node(name):
    return Concept(id=make_id("concept", name), type=HierarchyNodeType(), source="test")


def is_a(child, parent):
    return Relation(id=make_id("relation", child.id, parent.id), kind="is_a", sources=[child.id],
                    target=parent.id, source="test")


def test_add_is_idempotent_but_ids_are_not_reusable(graph, concept):
    graph.add(concept)  # identical: fine
    with pytest.raises(GraphError, match="different content"):
        graph.add(concept.model_copy(update={"definition": "changed"}))
    with pytest.raises(TypeError):
        graph.add("not a record")


def test_vectors_are_content_addressed(graph):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    ref = graph.add_vector(a)
    assert graph.add_vector(a.copy()) == ref and len(graph.vectors) == 1
    assert ref == vector_ref(a) and ref.shape == (2, 3) and ref.dtype == "float32"
    assert array_sha256(a) != array_sha256(a.astype(np.float64))
    assert array_sha256(a) != array_sha256(a.reshape(3, 2))
    np.testing.assert_array_equal(graph.vector(ref), a)
    graph.vectors[ref.key] = a + 1
    with pytest.raises(GraphError, match="does not match"):
        graph.vector(ref)


def test_validate_reports_dangling_references_and_stray_vectors(graph, concept, model_ref):
    ref = graph.add_vector(np.ones(4, dtype=np.float32))
    ghost = make_id("concept", "ghost")
    graph.add(Grounding(id=make_id("grounding", 1), concept_id=ghost, model=model_ref, locus=resid(), measure=ref))
    graph.add(Relation(id=make_id("relation", 1), kind="is_a", sources=[concept.id], target=ghost, source="t"))
    graph.add(Evidence(id=make_id("evidence", 1), subjects=[make_id("grounding", 404)], claim="c", test="t",
                       level=EvidenceLevel.L0_PROPOSED, metric="m", value=0.0, recorded_at=T0))
    graph.vectors["v_" + "f" * 16] = np.zeros(2)
    problems = graph.problems()
    assert len(problems) == 4
    assert any("not in concepts" in p and p.startswith("g_") for p in problems)
    assert any("not in concepts" in p and p.startswith("r_") for p in problems)
    assert any("subject" in p for p in problems)
    assert any("not referenced" in p for p in problems)
    with pytest.raises(GraphError):
        graph.validate()


def test_missing_vector_is_a_problem(graph, concept, model_ref):
    ref = vector_ref(np.ones(4, dtype=np.float32))  # never added to the graph
    graph.add(Grounding(id=make_id("grounding", 1), concept_id=concept.id, model=model_ref, locus=resid(), measure=ref))
    assert any("missing" in p for p in graph.problems())


def test_is_a_cycles_are_detected_and_dags_are_allowed():
    a, b, c, d = (node(n) for n in "abcd")
    g = ConceptGraph("dag")
    g.add(a, b, c, d, is_a(b, a), is_a(c, a), is_a(d, b), is_a(d, c))  # d has two parents
    g.validate()
    assert g.parents(d.id) == sorted([b.id, c.id])
    assert g.descendants(a.id) == {b.id, c.id, d.id}
    g.add(is_a(a, d))
    assert any("cycle" in p for p in g.problems())


def _evidence(subject, value, model, n=0):
    ds = dataset_from_items("d", [1], source="test")
    return ds, Evidence(
        id=make_id("evidence", subject, value, model.id, n), subjects=[subject], claim="c", test="t",
        level=EvidenceLevel.L1_DECODABLE, metric="acc", value=value, seed=0, dataset_id=ds.id,
        baselines={"shuffled_labels": Baseline(k=200, mean=0.5, quantiles={"0.95": 0.6})},
        scope=Scope(models=[model]), recorded_at=T0)


def test_evidence_about_groundings_counts_for_the_concept_per_model(graph, concept):
    gemma, llama = ModelRef(id="gemma", revision="r1"), ModelRef(id="llama", revision="r2")
    ref = graph.add_vector(np.ones(4, dtype=np.float32))
    for model, value in ((gemma, 0.9), (llama, 0.4)):
        gr = Grounding(id=make_id("grounding", model.id), concept_id=concept.id, model=model,
                       locus=resid(), measure=ref)
        ds, ev = _evidence(gr.id, value, model)
        graph.add(gr, ds, ev)
    graph.validate()
    assert len(graph.evidence_for(concept.id)) == 2
    assert graph.evidence_for(concept.id, include_groundings=False) == []
    L1 = EvidenceLevel.L1_DECODABLE
    assert graph.profile(concept.id)[L1] == "mixed"
    # A result in one model says nothing about another.
    assert graph.profile(concept.id, model_id="gemma")[L1] == "supported"
    assert graph.profile(concept.id, model_id="llama")[L1] == "refuted"
    assert graph.profile(concept.id, model_id="qwen")[L1] == "untested"


def test_adding_evidence_does_not_change_the_concept(graph, concept):
    before = concept.content_json()
    ds, ev = _evidence(concept.id, 0.9, ModelRef(id="m", revision="r"))
    graph.add(ds, ev)
    assert graph.concepts[concept.id].content_json() == before


def test_assertions_are_bitemporal(graph, concept):
    """Sally believes X from turn 2; at turn 5 she updates. We record the update late."""
    def belief(n, **kw):
        return Assertion(id=make_id("assertion", n), holder="sally", modality="B",
                         content=ConceptExpr(predicate=concept.id, negated=n == 2), source="dialogue", **kw)

    later = T0 + timedelta(days=1)
    old = belief(1, valid_from=2, valid_to=5, recorded_at=T0)
    new = belief(2, valid_from=5, recorded_at=later)
    graph.add(old, new)
    graph.validate()
    ids = lambda **kw: [a.id for a in graph.assertions_at("sally", **kw)]  # noqa: E731
    assert ids(valid_time=3) == [old.id]                 # what she believed before the update
    assert ids(valid_time=6) == [new.id]                 # ... and after
    assert ids(valid_time=6, as_of=T0) == []             # but at T0 we had not recorded it yet
    assert ids(valid_time=1) == [] and ids(valid_time=5) == [new.id]
    assert graph.assertions_at("anne", valid_time=3) == []
    assert graph.assertions_at("sally", valid_time=T0) == []  # datetime axis: no turn-indexed records match


def test_supersession_respects_record_time(graph, concept):
    """A correction recorded later hides the old record only from then on."""
    content = ConceptExpr(predicate=concept.id)
    later = T0 + timedelta(days=1)
    fix = Assertion(id=make_id("assertion", "fix"), holder="world", modality="fact", content=content,
                    valid_from=0, recorded_at=later, source="correction")
    wrong = Assertion(id=make_id("assertion", "wrong"), holder="world", modality="fact",
                      content=content.model_copy(update={"negated": True}), valid_from=0,
                      recorded_at=T0, superseded_by=fix.id, source="first pass")
    graph.add(wrong, fix)
    graph.validate()
    assert [a.id for a in graph.assertions_at("world", 1, as_of=T0)] == [wrong.id]
    assert [a.id for a in graph.assertions_at("world", 1)] == [fix.id]


def test_content_hash_ignores_name_and_order_but_not_content(concept):
    other = node("other")
    g1, g2 = ConceptGraph("one"), ConceptGraph("two")
    g1.add(concept, other)
    g2.add(other, concept)
    assert g1.content_hash() == g2.content_hash()
    assert g1 != g2  # names differ
    g2.add(node("third"))
    assert g1.content_hash() != g2.content_hash()

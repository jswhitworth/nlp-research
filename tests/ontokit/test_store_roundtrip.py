"""P0 exit criterion: import a WordNet subtree, attach a grounding and evidence from a
real measurement, save, reload, compare equal. Core only: no torch."""

import json

import numpy as np
import pytest
from okhelpers import T0, WORDNET_FIXTURE, resid

from ontokit.geometry.decodability import decodability_test, record_decodability
from ontokit.ir import (Assertion, ConceptExpr, ConceptGraph, EvidenceLevel, ModelLocus, ModelRef,
                        TransferMap, assess, make_id, store)
from ontokit.ir.datasets import dataset_from_items
from ontokit.ir.io.wordnet import FixtureWordNet, import_subtree
from ontokit.ir.store import StoreError


def grounded_graph(shift: float = 2.0, seed: int = 0) -> ConceptGraph:
    """The feline subtree, with `cat.n.01` grounded by a difference-of-means probe on
    seeded synthetic activations that contain a planted direction of size `shift`."""
    g = import_subtree(FixtureWordNet(WORDNET_FIXTURE), "feline.n.01")
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=32)
    direction /= np.linalg.norm(direction)
    pos = rng.normal(size=(60, 32)) + shift * direction
    neg = rng.normal(size=(40, 32))
    result = decodability_test(pos, neg, seed=seed)
    dataset = dataset_from_items("synthetic-planted-direction", [{"shift": shift, "seed": seed}],
                                 source="numpy default_rng", synthetic=True)
    record_decodability(g, concept_id=g.resolve("wn30:cat.n.01").id,
                        model=ModelRef(id="synthetic/gaussian", revision=f"seed-{seed}"),
                        locus=resid(1), dataset=dataset, result=result,
                        claim="cat.n.01 is linearly decodable (synthetic data)", recorded_at=T0)
    return g


def test_round_trip_wordnet_subtree_with_grounding_and_evidence(data_dir):
    g = grounded_graph()
    assert g.summary() == {"concepts": 60, "datasets": 1, "groundings": 1, "relations": 59,
                           "evidence": 1, "transfer_maps": 0, "assertions": 0, "vectors": 1}
    manifest = store.save(g)
    loaded = store.load(g.name)

    assert loaded == g
    assert loaded.content_hash() == g.content_hash() == manifest["graph_sha256"]
    cat = loaded.resolve("wn30:cat.n.01")
    (grounding,) = loaded.groundings_of(cat.id)
    np.testing.assert_array_equal(loaded.vector(grounding.measure), g.vector(grounding.measure))
    assert grounding.intervene is None and grounding.estimator == "diff_of_means"
    (evidence,) = loaded.evidence_for(cat.id)
    assert evidence == next(iter(g.evidence.values()))
    assert evidence.baselines["shuffled_labels"].k == 200 and evidence.refs
    assert assess(evidence) == "supported"
    assert loaded.profile(cat.id)[EvidenceLevel.L1_DECODABLE] == "supported"
    assert loaded.profile(cat.id)[EvidenceLevel.L3_CAUSAL_SUPPRESSION] == "untested"
    assert (data_dir / "graphs" / g.name / "manifest.json").exists()


def test_a_null_result_round_trips_as_refuted():
    g = grounded_graph(shift=0.0)
    store.save(g)
    cat = g.resolve("wn30:cat.n.01")
    assert store.load(g.name).profile(cat.id)[EvidenceLevel.L1_DECODABLE] == "refuted"


def test_saving_is_reproducible_and_replaces_the_stored_graph():
    first = store.save(grounded_graph())
    second = store.save(grounded_graph())
    assert first["graph_sha256"] == second["graph_sha256"]
    changed = store.save(grounded_graph(seed=1))
    assert changed["graph_sha256"] != first["graph_sha256"]
    assert [m["graph_sha256"] for m in store.list_graphs()] == [changed["graph_sha256"]]


def test_round_trip_of_provisional_records(graph, concept, model_ref):
    ds = dataset_from_items("pairs", ["a", "b"], source="test")
    rotation = graph.add_vector(np.eye(4, dtype=np.float32))
    mean = graph.add_vector(np.zeros(4, dtype=np.float64))
    ml = ModelLocus(model=model_ref, locus=resid())
    graph.add(ds, TransferMap(id=make_id("transfer_map", 1), source=ml, target="hub", n_components=4,
                              kind="procrustes_scale", rotation=rotation, means=(mean, mean), fit_on=ds.id,
                              transfer_acc=0.41, self_swap_acc=0.55))
    graph.add(Assertion(id=make_id("assertion", 1), holder="sally", modality="B",
                        content=ConceptExpr(predicate=concept.id, text="the marble is in the basket"),
                        valid_from=T0, recorded_at=T0, source="dialogue#1", confidence=0.8))
    store.save(graph)
    loaded = store.load(graph.name)
    assert loaded == graph
    assert loaded.vectors[mean.key].dtype == np.float64


def test_empty_graph_round_trips():
    store.save(ConceptGraph("empty"))
    assert store.load("empty") == ConceptGraph("empty")


def test_load_detects_tampering(data_dir):
    g = grounded_graph()
    store.save(g)
    directory = data_dir / "graphs" / g.name
    vectors = directory / "vectors.safetensors"
    original = vectors.read_bytes()
    vectors.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(StoreError, match="sha256 mismatch"):
        store.load(g.name)
    vectors.write_bytes(original)
    assert store.load(g.name) == g

    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["graph_sha256"] = "0" * 64
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(StoreError, match="content hash"):
        store.load(g.name)
    assert store.load(g.name, verify=False) == g


def test_save_refuses_an_inconsistent_graph(graph, concept, model_ref):
    from ontokit.ir import GraphError, Grounding, vector_ref

    graph.add(Grounding(id=make_id("grounding", 1), concept_id=concept.id, model=model_ref, locus=resid(),
                        measure=vector_ref(np.ones(3, dtype=np.float32))))
    with pytest.raises(GraphError, match="missing"):
        store.save(graph)
    assert store.list_graphs() == []


def test_store_errors(data_dir):
    with pytest.raises(StoreError, match="no stored graph"):
        store.load("nope")
    with pytest.raises(StoreError, match="must match"):
        store.save(ConceptGraph("../escape"))
    store.save(ConceptGraph("old"))
    path = data_dir / "graphs" / "old" / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema_version": "9.9.9"}))
    with pytest.raises(StoreError, match="schema"):
        store.load("old")


def test_typed_columns_are_queryable_with_sql(model_ref):
    """A locus sweep must be queryable without parsing JSON."""
    from ontokit.ir import Grounding

    g = grounded_graph()
    cat = g.resolve("wn30:cat.n.01").id
    ref = g.add_vector(np.ones(8, dtype=np.float32))
    for layer in range(6):
        g.add(Grounding(id=make_id("grounding", "sweep", layer), concept_id=cat, model=model_ref,
                        locus=resid(layer), measure=ref))
    store.save(g)
    con = store.connect(g.name)
    rows = con.execute("SELECT layer_lo, count(*) FROM groundings WHERE model_id = ? AND site = 'resid_post' "
                       "AND layer_lo BETWEEN 2 AND 4 GROUP BY 1 ORDER BY 1", [model_ref.id]).fetchall()
    assert rows == [(2, 1), (3, 1), (4, 1)]
    status = con.execute("SELECT level, status, rule_version FROM evidence").fetchall()
    assert status == [(1, "supported", "p0.1")]
    joined = con.execute("SELECT c.label FROM relations r JOIN concepts c ON c.id = r.sources[1] "
                         "WHERE r.target = ? ORDER BY 1", [g.resolve("wn30:feline.n.01").id]).fetchall()
    assert joined == [("big cat",), ("cat",)]

"""JSON-LD export and the bench registry / stub runner."""

import csv
import json

import pytest
from okhelpers import WORDNET_FIXTURE
from pydantic import ValidationError

from ontokit.bench import registry, runner
from ontokit.bench.registry import MetricTarget, Target
from ontokit.ir.io.jsonld import to_jsonld
from ontokit.ir.io.wordnet import FixtureWordNet, concept_id, import_subtree
from ontokit.ir.loci import parse_loci
from ontokit.paths import REPO_ROOT

# ------------------------------------------------------------------------ JSON-LD


def test_jsonld_symbolic_projection():
    g = import_subtree(FixtureWordNet(WORDNET_FIXTURE), "feline.n.01")
    doc = json.loads(json.dumps(to_jsonld(g)))  # must be plain JSON
    assert doc["@context"]["skos"] == "http://www.w3.org/2004/02/skos/core#"
    assert doc["@context"]["broader"] == {"@id": "skos:broader", "@type": "@id"}
    nodes = {n["@id"]: n for n in doc["@graph"]}
    scheme = nodes["ontokit:graph/wn-feline-n-01"]
    assert scheme["@type"] == "skos:ConceptScheme" and scheme["ontokit:graphHash"] == g.content_hash()
    concepts = [n for n in doc["@graph"] if n["@type"] == "skos:Concept"]
    assert len(concepts) == 60
    cat = nodes[f"ontokit:{concept_id('cat.n.01')}"]
    assert cat["prefLabel"] == {"@value": "cat", "@language": "en"}
    assert cat["altLabel"] == [{"@value": "true cat", "@language": "en"}]
    assert cat["notation"] == ["wn30:cat.n.01"]
    assert cat["broader"] == [f"ontokit:{concept_id('feline.n.01')}"]
    assert cat["evidenceProfile"]["L1"] == "untested" and cat["groundingCount"] == 0
    assert "broader" not in nodes[f"ontokit:{concept_id('feline.n.01')}"]
    # is_a is carried by skos:broader, so no separate relation nodes for it
    assert not [n for n in doc["@graph"] if n["@type"] == "ontokit:Relation"]


# -------------------------------------------------------------------------- bench


def test_registry_loads_the_plan_targets():
    targets = registry.load_targets()
    assert len(targets) == 22
    assert len({t.id for t in targets}) == 22
    modules = {m.strip() for t in targets for m in t.module.split("/")}
    assert {"G-2", "G-4", "G-5", "G-6", "G-7", "G-10", "A-2", "A-3", "A-5", "A-6", "V-4", "V-5",
            "V-7", "D-4", "R-1", "S-1", "S-3", "S-4", "W-4", "C-1", "C-2", "C-5"} <= modules
    for t in targets:
        assert t.dataset and t.refs and t.metrics


def test_every_target_cites_a_document_in_the_corpus_manifest():
    with (REPO_ROOT / "resources" / "manifest.csv").open() as f:
        docs = {row["id"] for row in csv.DictReader(f)}
    cited = {ref.split("#")[0] for t in registry.targets() for ref in t.refs}
    assert cited <= docs, sorted(cited - docs)


def test_blog_sourced_targets_are_flagged():
    flagged = {t.id for t in registry.targets() if t.unreviewed_source}
    assert flagged == {t.id for t in registry.targets() if any(r.startswith("platos-key#") for r in t.refs)}
    assert flagged == {"a5-swap-transfer", "a6-hub-chains-compression"}


def test_known_values_and_filters():
    (g5,) = registry.select(module="G-5")
    assert g5.model == "Llama-3.1-8B" and g5.refs == ["hierarchical-concepts#17"]
    assert {m.name: m.value for m in g5.metrics} == {
        "lhe_accuracy": 0.75, "lhe_causality": 0.56, "svm_accuracy": 0.55, "svm_causality": 0.35}
    assert [t.id for t in registry.select(["s3-dtom-track"])] == ["s3-dtom-track"]
    assert {t.phase for t in registry.select(phase="P1")} == {"P1"} and len(registry.select(phase="P1")) == 5
    assert registry.select(module="V-2")[0].id == "s1-bigtom-caa-backward-belief"
    with pytest.raises(KeyError, match="unknown target"):
        registry.select(["nope"])


def test_metric_target_rules_and_tolerances():
    m = MetricTarget(name="acc", value=0.75, tolerance=0.05)
    assert m.bounds() == pytest.approx((0.70, 0.80)) and m.accepts(0.71) and not m.accepts(0.69)
    r = MetricTarget(name="delta", range=(5.1, 14.4), tolerance=1.5)
    assert r.accepts(3.7) and r.accepts(15.0) and not r.accepts(16.0)
    rel = MetricTarget(name="x", value=10.0, tolerance=0.1, tolerance_kind="rel")
    assert rel.accepts(10.9) and not rel.accepts(11.1)
    floor = MetricTarget(name="f1", value=78.0, tolerance=3.0, comparison="at_least")
    assert floor.accepts(99.0) and floor.accepts(75.5) and not floor.accepts(74.0)
    label = MetricTarget(name="shape", label="circular")
    assert label.accepts("circular") and not label.accepts("linear") and label.bounds() is None
    assert m.expected() == "0.75 ±0.05" and floor.expected() == ">= 78 ±3"
    for bad in (dict(name="a"), dict(name="a", value=1.0), dict(name="a", value=1.0, label="x", tolerance=1),
                dict(name="a", label="x", tolerance=0.1), dict(name="a", range=(2, 1), tolerance=0.1),
                dict(name="Bad Name", value=1.0, tolerance=0.1)):
        with pytest.raises(ValidationError):
            MetricTarget(**bad)
    with pytest.raises(ValidationError, match="corpus ref"):
        Target(id="t", module="G-1", phase="P1", tier="T0", dataset="d", refs=["Park 2024"], metrics=[m])


def test_registry_rejects_duplicate_ids(tmp_path):
    t = {"id": "t", "module": "G-1", "phase": "P1", "tier": "T0", "dataset": "d", "refs": ["lrh-geometry#17"],
         "metrics": [{"name": "m", "label": "x"}]}
    path = tmp_path / "targets.yaml"
    path.write_text(json.dumps({"schema": 1, "targets": [t, t]}))  # JSON is YAML
    with pytest.raises(ValueError, match="duplicate target ids"):
        registry.load_targets(path)
    path.write_text(json.dumps({"schema": 2, "targets": []}))
    with pytest.raises(ValueError, match="schema"):
        registry.load_targets(path)


def test_stub_runner_reports_not_implemented_for_every_target():
    runs = runner.run()
    assert len(runs) == 22
    assert {r.status for r in runs} == {"not_implemented"}
    assert all("no implementation yet" in r.detail and r.target.phase in r.detail for r in runs)


def test_runner_scores_a_registered_implementation(monkeypatch):
    monkeypatch.setattr(runner, "IMPLEMENTATIONS", {})
    (target,) = registry.select(["s3-dtom-track"])

    @runner.implements("s3-dtom-track")
    def measured(_target):
        return {"accuracy_post_update_belief": 64.5, "accuracy_pre_update_belief": 26.0}

    assert runner.run_target(target).status == "passed"
    runner.IMPLEMENTATIONS["s3-dtom-track"] = lambda t: {"accuracy_post_update_belief": 90.0}
    failed = runner.run_target(target)
    assert failed.status == "failed" and len(failed.failures) == 2  # one off, one missing
    runner.IMPLEMENTATIONS["s3-dtom-track"] = lambda t: 1 / 0
    assert runner.run_target(target).status == "error"


# --------------------------------------------------------------------- locus specs


def test_parse_loci():
    assert [l.key() for l in parse_loci("resid_post:12")] == ["resid_post.l12.tlast"]
    assert [l.key() for l in parse_loci("attn_z:10:3@all")] == ["attn_z.l10.h3.tall"]
    assert [l.layer for l in parse_loci("mlp_out:0-3@first")] == [0, 1, 2, 3]
    assert parse_loci("logits@-1")[0].token_position == -1
    for bad in ("resid_post", "resid_post:3-1", "nowhere:1", "a:b:c:d", "attn_z:1"):
        with pytest.raises(ValueError):
            parse_loci(bad)

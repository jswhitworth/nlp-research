"""WordNet import: from the committed fixture, a synthetic DAG, and the pinned download."""

import pytest
from okhelpers import WORDNET_FIXTURE

from ontokit.ir.io import wordnet
from ontokit.ir.io.wordnet import (FixtureWordNet, Synset, WordNetError, collect_subtree,
                                   concept_id, import_subtree, subtree_lemmas)


def test_import_fixture_subtree():
    g = import_subtree(FixtureWordNet(WORDNET_FIXTURE), "feline.n.01")
    g.validate()
    assert g.name == "wn-feline-n-01"
    assert g.summary()["concepts"] == 60 and g.summary()["relations"] == 59
    cat = g.resolve("wn30:cat.n.01")
    assert cat.id == concept_id("cat.n.01") and cat.id.startswith("c_") and "cat" not in cat.id
    assert cat.type.kind == "hierarchy_node" and cat.source == "wordnet-3.0"
    assert [label.text for label in cat.labels] == ["cat", "true cat"]
    assert all(label.human_verified and not label.llm_generated for label in cat.labels)
    assert cat.definition.startswith("feline mammal")
    feline = g.resolve("wn30:feline.n.01")
    assert g.parents(cat.id) == [feline.id] and g.parents(feline.id) == []
    assert {g.concepts[c].aliases[0].value for c in g.children(feline.id)} == {"cat.n.01", "big_cat.n.01"}
    assert all(r.kind == "is_a" and r.source == "wordnet-3.0" for r in g.relations.values())
    assert "lion" in subtree_lemmas(g, g.resolve("wn30:big_cat.n.01").id)


def test_import_is_deterministic_and_idempotent():
    source = FixtureWordNet(WORDNET_FIXTURE)
    g1 = import_subtree(source, "feline.n.01")
    g2 = import_subtree(source, "feline.n.01")
    assert g1 == g2 and g1.content_hash() == g2.content_hash()
    again = import_subtree(source, "big_cat.n.01", graph=g1)  # overlapping subtree: no change
    assert again is g1 and g1.content_hash() == g2.content_hash()


def test_max_depth_limits_the_subtree():
    source = FixtureWordNet(WORDNET_FIXTURE)
    assert set(collect_subtree(source, "feline.n.01", max_depth=0)) == {"feline.n.01"}
    assert set(collect_subtree(source, "feline.n.01", max_depth=1)) == {"feline.n.01", "cat.n.01", "big_cat.n.01"}
    g = import_subtree(source, "feline.n.01", max_depth=1, graph_name="shallow")
    assert g.name == "shallow" and g.summary()["relations"] == 2


def test_unknown_synset():
    with pytest.raises(WordNetError, match="no synset"):
        import_subtree(FixtureWordNet(WORDNET_FIXTURE), "dog.n.01")


class DiamondSource:
    """WordNet is a DAG: `d` has two parents, one of them outside the subtree of `b`."""

    data = {"a": ((), ("b", "c")), "b": (("a",), ("d",)), "c": (("a",), ("d",)), "d": (("b", "c"), ())}

    def synset(self, name):
        hypernyms, hyponyms = self.data[name]
        return Synset(name=name, offset=0, pos="n", definition=name, lemmas=(name,),
                      hypernyms=hypernyms, hyponyms=hyponyms)


def test_multiple_inheritance_keeps_every_edge_inside_the_subtree():
    g = import_subtree(DiamondSource(), "a")
    g.validate()
    assert g.summary() == {**g.summary(), "concepts": 4, "relations": 4}
    assert len(g.parents(concept_id("d"))) == 2
    only_b = import_subtree(DiamondSource(), "b")  # c is outside: its edge to d is dropped
    assert only_b.summary()["concepts"] == 2 and only_b.parents(concept_id("d")) == [concept_id("b")]


def test_pinned_source_metadata():
    assert wordnet.WORDNET_VERSION == "3.0"
    assert wordnet.NLTK_DATA_COMMIT in wordnet.WORDNET_URL and len(wordnet.NLTK_DATA_COMMIT) == 40
    assert len(wordnet.WORDNET_SHA256) == 64


@pytest.mark.wordnet
def test_real_wordnet_matches_fixture_and_has_multiple_inheritance(monkeypatch):
    """Runs against the pinned download in the repo's data/ directory, if present."""
    monkeypatch.delenv("ONTOKIT_DATA")
    if not (wordnet.default_root() / "data.noun").exists():
        pytest.skip("WordNet not downloaded (make wordnet)")
    real = wordnet.NltkWordNet()
    assert import_subtree(real, "feline.n.01") == import_subtree(FixtureWordNet(WORDNET_FIXTURE), "feline.n.01")
    animals = import_subtree(real, "animal.n.01")
    animals.validate()
    assert animals.summary()["concepts"] == 3999
    dog = animals.resolve("wn30:dog.n.01")
    assert {animals.concepts[p].aliases[0].value for p in animals.parents(dog.id)} == {
        "canine.n.02", "domestic_animal.n.01"}

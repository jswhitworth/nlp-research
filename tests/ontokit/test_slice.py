"""The P0 vertical slice: WordNet subtree -> activations from a tiny model -> probe with a
shuffled-label null -> grounding and evidence -> store, and back.

The model is random, so the *value* is not a finding. The test checks that the whole path
runs, is deterministic, and yields evidence the rule can assess."""

import numpy as np
import pytest

pytestmark = pytest.mark.models
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from okhelpers import T0, WORDNET_FIXTURE  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from ontokit.cli import app  # noqa: E402
from ontokit.ir import EvidenceLevel, Locus, assess, store  # noqa: E402
from ontokit.ir.io.wordnet import FixtureWordNet, import_subtree, subtree_lemmas  # noqa: E402
from ontokit.models.cache import ActivationCache  # noqa: E402
from ontokit.models.ground import ground_contrast  # noqa: E402
from ontokit.models.tiny import tiny_model, tiny_ref, word_tokenizer  # noqa: E402

LOCUS = Locus(site="resid_post", layer=1)


def run_slice(kind="llama", seed=0):
    graph = import_subtree(FixtureWordNet(WORDNET_FIXTURE), "feline.n.01")
    tokenizer = word_tokenizer(subtree_lemmas(graph, graph.resolve("wn30:feline.n.01").id))
    model = tiny_model(kind, vocab_size=len(tokenizer), seed=seed)
    ref = tiny_ref(kind, model, tokenizer)
    out = ground_contrast(graph, concept="wn30:cat.n.01", against="wn30:big_cat.n.01", model=model,
                          tokenizer=tokenizer, ref=ref, locus=LOCUS, cache=ActivationCache(), seed=seed,
                          recorded_at=T0)
    return graph, ref, *out


@pytest.mark.parametrize("kind", ["llama", "gemma2"])
def test_wordnet_concept_grounded_in_a_tiny_model_round_trips(kind):
    graph, ref, grounding, evidence, result, activations = run_slice(kind)
    graph.validate()
    cat = graph.resolve("wn30:cat.n.01")

    # dataset: lemmas of the two subtrees, hashed
    (dataset,) = graph.datasets.values()
    assert dataset.name == "wn30:cat.n.01-vs-wn30:big_cat.n.01/lemmas"
    assert dataset.n_items == result.n_train + result.n_test and not dataset.llm_generated
    assert not activations.hit and activations.forward_passes == dataset.n_items

    # grounding: a measurement vector at a named locus of a pinned model; no causal claim
    assert grounding.concept_id == cat.id and grounding.model == ref and grounding.locus == LOCUS
    assert grounding.intervene is None and grounding.dataset_id == dataset.id
    direction = graph.vector(grounding.measure)
    assert direction.shape == (32,) and direction.dtype == np.float32 and np.isfinite(direction).all()

    # evidence: a real measurement with its null, assessable by the rule
    assert evidence.level == EvidenceLevel.L1_DECODABLE and evidence.subjects == [grounding.id]
    null = evidence.baselines["shuffled_labels"]
    assert null.k == 200 and 0.3 < null.mean < 0.7 and "0.95" in null.quantiles
    assert 0.0 <= evidence.value <= 1.0 and evidence.ci[0] <= evidence.value <= evidence.ci[1]
    assert evidence.scope.models == [ref] and evidence.scope.token_scope == "mixed" and evidence.scope.notes
    assert evidence.seed == 0 and evidence.dataset_id == dataset.id
    status = assess(evidence)
    assert status in ("supported", "refuted", "inconclusive")
    profile = graph.profile(cat.id)
    assert profile[EvidenceLevel.L1_DECODABLE] == status
    assert profile[EvidenceLevel.L3_CAUSAL_SUPPRESSION] == "untested"

    # store round trip
    store.save(graph)
    loaded = store.load(graph.name)
    assert loaded == graph
    np.testing.assert_array_equal(loaded.vector(loaded.groundings[grounding.id].measure), direction)
    assert loaded.profile(cat.id) == profile

    # and the CLI shows it
    shown = CliRunner().invoke(app, ["concepts", "show", "wn30:cat.n.01", "-g", graph.name])
    assert shown.exit_code == 0, shown.output
    assert "diff_of_means" in shown.output and "balanced_accuracy=" in shown.output
    assert f"L1_DECODABLE: {status.upper()}" in shown.output and "shuffled_labels q95=" in shown.output


def test_the_slice_is_deterministic_and_cached():
    g1, _, grounding1, evidence1, _, _ = run_slice()
    g2, _, grounding2, evidence2, _, activations2 = run_slice()  # same data dir: cache hit
    assert activations2.hit and activations2.forward_passes == 0
    assert (grounding1, evidence1) == (grounding2, evidence2)
    assert g1 == g2 and g1.content_hash() == g2.content_hash()
    g3, _, _, evidence3, _, _ = run_slice(seed=1)  # other weights and split: another result
    assert evidence3.id != evidence1.id and g3.content_hash() != g1.content_hash()


def test_cli_cache_command_on_a_tiny_model(tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("lion\ntiger\n\nbig cat\n")
    args = ["cache", "--model", "tiny:gemma2", "--prompts-file", str(prompts),
            "--locus", "resid_post:0-2", "--locus", "attn_z:1:3@first", "--device", "cpu"]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output
    assert first.output.startswith("MISS") and "3 prompts x 4 loci" in first.output and "forward passes: 3" in first.output
    second = CliRunner().invoke(app, args)
    assert second.output.startswith("HIT") and "forward passes: 0" in second.output
    sha = lambda out: out.split("activations sha256 ")[1].split()[0]  # noqa: E731
    assert sha(first.output) == sha(second.output)
    bad = CliRunner().invoke(app, [*args[:5], "--locus", "resid_post:99"])
    assert bad.exit_code == 1 and "out of range" in bad.output

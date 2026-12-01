"""Grounding a WordNet concept in a model: the P0 end-to-end slice.

`ground_contrast` runs the whole path once: prompts from WordNet lemmas, activations
through the cache, a difference-of-means probe with its shuffled-label null, then a
`Dataset`, a `Grounding` and an L1 `Evidence` record in the graph. It exists to exercise
the IR against a real measurement; P1 replaces the estimator and adds controls.

Known limits, recorded in the evidence scope: items are single lemmas with no context
(the corpus papers use unembeddings of single tokens, geometry-of-concepts-dissertation#37,
or contextual prompts); the split is by lemma, not by synset; multi-word lemmas are read
at their last token.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import torch

from ..geometry.decodability import DecodabilityResult, decodability_test, record_decodability
from ..ir.datasets import dataset_from_items
from ..ir.graph import ConceptGraph
from ..ir.io.wordnet import SOURCE, subtree_lemmas
from ..ir.schema import Evidence, Grounding, Locus, ModelRef
from .cache import ActivationCache, ActivationRequest, ActivationResult


def _alias(graph: ConceptGraph, cid: str) -> str:
    c = graph.concepts[cid]
    return f"{c.aliases[0].scheme}:{c.aliases[0].value}" if c.aliases else cid


def ground_contrast(graph: ConceptGraph, *, concept: str, against: str, model, tokenizer,
                    ref: ModelRef, locus: Locus, cache: ActivationCache, seed: int = 0,
                    k_null: int = 200, device: str = "cpu", dtype: str = "float32",
                    recorded_at: datetime | None = None,
                    ) -> tuple[Grounding, Evidence, DecodabilityResult, ActivationResult]:
    """Test whether `concept` is linearly decodable against `against` at `locus`.

    Positives are the lemmas of `concept` and its descendants, negatives those of
    `against` and its descendants; lemmas in both sets are dropped. The grounding is
    attached to `concept`. Returns the new grounding and evidence, the raw result and the
    cache result (whose `hit` says whether any forward pass ran).
    """
    pos_id, neg_id = graph.resolve(concept).id, graph.resolve(against).id
    pos_all, neg_all = set(subtree_lemmas(graph, pos_id)), set(subtree_lemmas(graph, neg_id))
    pos, neg = sorted(pos_all - neg_all), sorted(neg_all - pos_all)
    items = [{"text": t, "label": 1} for t in pos] + [{"text": t, "label": 0} for t in neg]
    name = f"{_alias(graph, pos_id)}-vs-{_alias(graph, neg_id)}/lemmas"
    dataset = dataset_from_items(name, items, source=f"{SOURCE} lemmas of two subtrees",
                                 license="WordNet 3.0 license")

    request = ActivationRequest(model=ref, prompts=tuple(pos + neg), loci=(locus,), dtype=dtype,
                                device=device, seed=seed)
    activations = cache.get_or_compute(request, model, tokenizer)
    x = activations.stack(locus).to(dtype=torch.float32).numpy().astype(np.float64)
    result = decodability_test(x[: len(pos)], x[len(pos):], seed=seed, k_null=k_null)

    grounding, evidence = record_decodability(
        graph, concept_id=pos_id, model=ref, locus=locus, dataset=dataset, result=result,
        claim=(f"{_alias(graph, pos_id)} is linearly decodable against {_alias(graph, neg_id)} "
               f"at {locus.key()} of {ref.id}"),
        token_scope="mixed", domains=["wordnet-nouns"],
        notes="bare lemmas without context; split by lemma, not by synset; last token of multi-word lemmas",
        recorded_at=recorded_at,
    )
    return grounding, evidence, result, activations

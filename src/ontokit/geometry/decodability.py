"""Is a binary concept linearly decodable at a locus? The P0 vertical slice.

Method: a difference-of-means direction fitted on a training split, used as a classifier
with a midpoint threshold (a "mass-mean" probe, beliefs-in-heads#7; difference of means
is also the lrh-geometry#17 estimator). The score is balanced accuracy on a held-out
split. The control is K label shuffles on the same split (control task, brittle-minds#14):
the result must beat the null's tail quantile, not its mean (aristotelian-view#16-#20).

This is *not* the full G-2 estimator set, and it makes no causal claim: the direction is
stored as a measurement vector only, because decodable does not imply used
(hierarchical-concepts#21). Splitting is by item; for WordNet data the caller should
split by synset, since leakage through shared hyponyms manufactures structure
(geometry-of-concepts-dissertation#76, #77).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from ..ir.graph import ConceptGraph
from ..ir.schema import (Dataset, Evidence, EvidenceLevel, Grounding, Locus, ModelRef, Scope,
                         make_id)
from .controls import baseline_from_samples, shuffled_labels

ESTIMATOR = "diff_of_means"
TEST = "decodability/diff_of_means+shuffled_labels"
REFS = ["beliefs-in-heads#7", "lrh-geometry#17", "brittle-minds#14", "aristotelian-view#16"]


def diff_of_means(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """mean(pos) - mean(neg), for arrays of shape (n, d)."""
    return pos.mean(axis=0) - neg.mean(axis=0)


def balanced_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """Mean of the per-class accuracies of `score > threshold` against boolean labels."""
    pred = scores > threshold
    return 0.5 * (float(pred[labels].mean()) + float((~pred[~labels]).mean()))


def _fit_score(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray):
    xt, yt = x[train], y[train]
    mu_pos, mu_neg = xt[yt].mean(axis=0), xt[~yt].mean(axis=0)
    direction = mu_pos - mu_neg
    threshold = float(direction @ (mu_pos + mu_neg) / 2.0)
    return direction, threshold, x[test] @ direction


@dataclass(frozen=True)
class DecodabilityResult:
    direction: np.ndarray        # (d,) float32, fitted on the training split
    threshold: float
    accuracy: float              # balanced accuracy on the held-out split
    ci: tuple[float, float]      # stratified percentile bootstrap over held-out items
    ci_level: float
    n_train: int
    n_test: int
    null_accuracies: np.ndarray  # (k_null,) balanced accuracy under shuffled labels
    seed: int
    test_fraction: float


def decodability_test(pos: np.ndarray, neg: np.ndarray, *, seed: int, k_null: int = 200,
                      test_fraction: float = 0.3, ci_level: float = 0.95,
                      n_bootstrap: int = 1000) -> DecodabilityResult:
    """Fit and score a difference-of-means probe, with its shuffled-label null.

    `pos` and `neg` are (n, d) activations for items with and without the concept. One
    seeded, class-stratified train/test split is used for the real fit and for all
    `k_null` shuffled refits, so the null differs from the result only in the labels.
    """
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError("pos and neg must be (n, d) arrays of the same width")
    if min(len(pos), len(neg)) < 4:
        raise ValueError("need at least 4 items per class to split")
    rng = np.random.default_rng(seed)
    x = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos), bool), np.zeros(len(neg), bool)])

    test_idx = []
    for cls in (True, False):
        idx = rng.permutation(np.flatnonzero(y == cls))
        n_test = min(max(1, round(test_fraction * len(idx))), len(idx) - 2)
        test_idx.append(idx[:n_test])
    test = np.sort(np.concatenate(test_idx))
    train = np.setdiff1d(np.arange(len(y)), test)

    direction, threshold, scores = _fit_score(x, y, train, test)
    y_test = y[test]
    accuracy = balanced_accuracy(scores, y_test, threshold)

    pos_i, neg_i = np.flatnonzero(y_test), np.flatnonzero(~y_test)
    boot = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        pick = np.concatenate([rng.choice(pos_i, len(pos_i)), rng.choice(neg_i, len(neg_i))])
        boot[b] = balanced_accuracy(scores[pick], y_test[pick], threshold)
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    ci = (min(float(lo), accuracy), max(float(hi), accuracy))

    null = np.empty(k_null)
    for k in range(k_null):
        y_perm = shuffled_labels(y, rng)
        # Keep both classes on both sides of the fixed split; redraw the rare failures.
        while not (y_perm[train].any() and (~y_perm[train]).any()
                   and y_perm[test].any() and (~y_perm[test]).any()):
            y_perm = shuffled_labels(y, rng)
        _, t_perm, s_perm = _fit_score(x, y_perm, train, test)
        null[k] = balanced_accuracy(s_perm, y_perm[test], t_perm)

    return DecodabilityResult(direction=direction.astype(np.float32), threshold=threshold,
                              accuracy=accuracy, ci=ci, ci_level=ci_level, n_train=len(train),
                              n_test=len(test), null_accuracies=null, seed=seed,
                              test_fraction=test_fraction)


def record_decodability(graph: ConceptGraph, *, concept_id: str, model: ModelRef, locus: Locus,
                        dataset: Dataset, result: DecodabilityResult, claim: str,
                        token_scope: str | None = None, domains: list[str] | None = None,
                        notes: str | None = None,
                        recorded_at: datetime | None = None) -> tuple[Grounding, Evidence]:
    """Write a decodability result into a graph: the dataset, a `Grounding` holding the
    direction as a *measurement* vector, and an L1 `Evidence` record with the
    shuffled-label null. Whether the evidence supports the claim is not stored; see
    `ontokit.ir.evidence.assess`."""
    graph.add(dataset)
    ref = graph.add_vector(result.direction)
    grounding = Grounding(
        id=make_id("grounding", concept_id, model.id, model.revision, locus.key(), ESTIMATOR,
                   dataset.id, result.seed),
        concept_id=concept_id, model=model, locus=locus, inner_product="euclidean",
        measure=ref, estimator=ESTIMATOR, dataset_id=dataset.id, seed=result.seed,
    )
    evidence = Evidence(
        id=make_id("evidence", grounding.id, TEST, dataset.id, result.seed, len(result.null_accuracies)),
        subjects=[grounding.id], claim=claim, test=TEST, level=EvidenceLevel.L1_DECODABLE,
        metric="balanced_accuracy", value=result.accuracy, higher_is_better=True,
        n=result.n_test, ci=result.ci, ci_level=result.ci_level,
        baselines={"shuffled_labels": baseline_from_samples(result.null_accuracies)},
        secondary={"threshold": result.threshold, "n_train": float(result.n_train),
                   "test_fraction": result.test_fraction},
        seed=result.seed, dataset_id=dataset.id,
        scope=Scope(models=[model], token_scope=token_scope, domains=domains or [], notes=notes),
        refs=REFS, recorded_at=recorded_at or datetime.now(timezone.utc),
    )
    graph.add(grounding, evidence)
    return grounding, evidence

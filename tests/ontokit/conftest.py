"""Shared fixtures for the ontokit tests.

Core tests run without torch. Tests marked `models` build tiny random models in-process
(no downloads) and are skipped if the [models] extra is absent, unless
ONTOKIT_REQUIRE_MODELS=1 (set by `make test`), in which case a missing extra is an error.
"""

import os

import numpy as np
import pytest
from okhelpers import HAS_MODELS

from ontokit.ir import Concept, ConceptGraph, DirectionType, ModelRef, make_id


def pytest_collection_modifyitems(config, items):
    if HAS_MODELS:
        return
    if os.environ.get("ONTOKIT_REQUIRE_MODELS") == "1":
        raise pytest.UsageError("ONTOKIT_REQUIRE_MODELS=1 but torch/transformers are not installed "
                                "(run: uv sync --extra models)")
    skip = pytest.mark.skip(reason="needs the [models] extra")
    for item in items:
        if "models" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    """Point ontokit's data directory at a temp dir for every test."""
    d = tmp_path / "ontokit-data"
    monkeypatch.setenv("ONTOKIT_DATA", str(d))
    return d


@pytest.fixture
def model_ref():
    return ModelRef(id="test/model", revision="0123456789abcdef")


@pytest.fixture
def concept():
    return Concept(id=make_id("concept", "test", "x"), type=DirectionType(), source="test")


@pytest.fixture
def graph(concept):
    g = ConceptGraph("test")
    g.add(concept)
    return g


@pytest.fixture
def rng():
    return np.random.default_rng(0)

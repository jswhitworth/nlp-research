"""Constants and small builders shared by the ontokit tests (imported as a plain module:
this directory is deliberately not a package, which would shadow `ontokit` itself)."""

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from ontokit.ir import Locus

FIXTURES = Path(__file__).parent / "fixtures"
WORDNET_FIXTURE = FIXTURES / "wordnet_feline.json"
T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
HAS_MODELS = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"))


def resid(layer=1, **kw) -> Locus:
    return Locus(site="resid_post", layer=layer, **kw)

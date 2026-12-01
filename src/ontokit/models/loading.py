"""Loading hub models at pinned revisions. Never called by tests."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from ..ir.schema import ModelRef
from .devices import torch_dtype


@cache
def registry() -> dict[str, dict]:
    """The default models and their pinned revisions (`registry.yaml`)."""
    return yaml.safe_load((Path(__file__).parent / "registry.yaml").read_text())


def resolve_model(name_or_id: str, revision: str | None = None) -> ModelRef:
    """A registry short name (`gemma-2-2b`) or a hub id plus an explicit revision."""
    reg = registry()
    entry = reg.get(name_or_id) or next((e for e in reg.values() if e["id"] == name_or_id), None)
    if revision is None:
        if entry is None:
            raise ValueError(f"{name_or_id!r} is not in the model registry {sorted(reg)}; "
                             "pass --revision with a commit sha")
        revision = entry["revision"]
    return ModelRef(id=entry["id"] if entry else name_or_id, revision=revision)


def load_model(ref: ModelRef, *, device: str, dtype: str, local_files_only: bool = False):
    """Load a causal LM and its tokenizer from the hub cache (downloading if allowed and
    absent). Gated models need a logged-in Hugging Face account that accepted the licence."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ref.id, revision=ref.revision,
                                              local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        ref.id, revision=ref.revision, dtype=torch_dtype(dtype), local_files_only=local_files_only)
    return model.to(device).eval(), tokenizer

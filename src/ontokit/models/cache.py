"""Content-addressed activation cache (plan MA-1).

A request names a model revision, prompts, loci, dtype, device and seed. Its **run key**
is the sha256 of exactly those, so the same request always maps to the same key and a
repeated request is a cache hit that runs no forward pass.

Storage is per prompt, so work is shared between runs:

    shards/<ab>/<shard key>.safetensors   one prompt: `input_ids` plus one tensor per locus
    runs/<run key>.json                   the request, its shard keys and a digest

The shard key hashes (model id, revision, prompt, dtype, device kind, seed, special-token
setting). A new run computes only prompts that have no shard and loci a shard lacks, then
rewrites that shard with the union. The run's `activations_sha256` is a digest over the
requested tensors in request order: two machines that compute the same run can compare
one hash.

The device kind is part of the keys because cpu, mps and cuda give different values in
low precision; library versions are recorded in the run file but not hashed. Prompts run
one at a time without padding, which keeps token positions exact; batching is a P1
concern. The `seed` matters only for stochastic models, but is hashed so that a run is
fully described by its key.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from ..ir.schema import Locus, ModelRef, canonical_json, sha256_hex
from ..paths import activations_dir
from .devices import device_kind, seed_everything, torch_dtype
from .hooks import HookedModel

CACHE_VERSION = 1
INPUT_IDS = "input_ids"


@dataclass(frozen=True)
class ActivationRequest:
    model: ModelRef
    prompts: tuple[str, ...]
    loci: tuple[Locus, ...]
    dtype: str = "float32"
    device: str = "cpu"
    seed: int = 0
    add_special_tokens: bool = True

    def __post_init__(self) -> None:
        if not self.prompts or not self.loci:
            raise ValueError("a request needs at least one prompt and one locus")
        keys = [locus.key() for locus in self.loci]
        if len(set(keys)) != len(keys):
            raise ValueError("loci must be distinct")

    def _common(self) -> dict:
        return {"cache_version": CACHE_VERSION, "model": self.model.id,
                "revision": self.model.revision, "dtype": self.dtype,
                "device": device_kind(self.device), "seed": self.seed,
                "add_special_tokens": self.add_special_tokens}

    def key(self) -> str:
        """The run key: sha256 of model id, revision, prompts, loci, dtype, device, seed."""
        return sha256_hex(canonical_json({**self._common(), "prompts": list(self.prompts),
                                          "loci": [locus.key() for locus in self.loci]}))

    def shard_key(self, prompt: str) -> str:
        return sha256_hex(canonical_json({**self._common(), "prompt": prompt}))


@dataclass
class ActivationResult:
    request: ActivationRequest
    key: str
    hit: bool                    # True if no forward pass was needed
    forward_passes: int
    activations_sha256: str
    path: Path                   # the run file
    _cache: "ActivationCache" = field(repr=False, default=None)

    def get(self, locus: Locus) -> list[torch.Tensor]:
        """One tensor per prompt, in request order: shape (width,), or (seq, width) for
        token position `all`."""
        return [self._cache._read(self.request.shard_key(p), [locus.key()])[locus.key()]
                for p in self.request.prompts]

    def stack(self, locus: Locus) -> torch.Tensor:
        """(n_prompts, ...) tensor; requires equal shapes (any position except `all`,
        unless every prompt has the same length)."""
        return torch.stack(self.get(locus))

    def input_ids(self) -> list[torch.Tensor]:
        return [self._cache._read(self.request.shard_key(p), [INPUT_IDS])[INPUT_IDS]
                for p in self.request.prompts]


class ActivationCache:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else activations_dir()

    # -------------------------------------------------------------------- paths

    def _shard_path(self, shard_key: str) -> Path:
        return self.root / "shards" / shard_key[:2] / f"{shard_key}.safetensors"

    def _run_path(self, run_key: str) -> Path:
        return self.root / "runs" / f"{run_key}.json"

    def _present(self, shard_key: str) -> set[str]:
        path = self._shard_path(shard_key)
        if not path.exists():
            return set()
        with safe_open(str(path), framework="pt") as f:
            return set(f.keys())

    def _read(self, shard_key: str, names: list[str]) -> dict[str, torch.Tensor]:
        with safe_open(str(self._shard_path(shard_key)), framework="pt") as f:
            return {name: f.get_tensor(name) for name in names}

    # ------------------------------------------------------------------- lookup

    def missing(self, request: ActivationRequest) -> dict[str, list[Locus]]:
        """Prompt -> loci that still need computing (empty if the request is fully cached)."""
        out: dict[str, list[Locus]] = {}
        for prompt in dict.fromkeys(request.prompts):
            have = self._present(request.shard_key(prompt))
            need = [locus for locus in request.loci if locus.key() not in have]
            if need or INPUT_IDS not in have:
                out[prompt] = need
        return out

    def _digest(self, request: ActivationRequest) -> str:
        h = hashlib.sha256()
        names = [locus.key() for locus in request.loci]
        for prompt in request.prompts:
            tensors = self._read(request.shard_key(prompt), names)
            for name in names:
                t = tensors[name].contiguous()
                h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
                h.update(t.view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def lookup(self, request: ActivationRequest) -> ActivationResult | None:
        """The cached result for a request, or None if any part of it is missing."""
        path = self._run_path(request.key())
        if not path.exists() or self.missing(request):
            return None
        run = json.loads(path.read_text())
        return ActivationResult(request=request, key=request.key(), hit=True, forward_passes=0,
                                activations_sha256=run["activations_sha256"], path=path, _cache=self)

    # ------------------------------------------------------------------ compute

    def get_or_compute(self, request: ActivationRequest, model, tokenizer) -> ActivationResult:
        """Return the cached result, computing whatever is missing first.

        `model` must be the model the request names, already on `request.device`; the
        cache cannot check that, which is why a local model's revision should be its
        weights fingerprint (`ontokit.models.tiny.tiny_ref`).
        """
        cached = self.lookup(request)
        if cached is not None:
            return cached
        todo = self.missing(request)
        if todo:
            param = next(model.parameters())
            if param.dtype != torch_dtype(request.dtype):
                raise ValueError(f"model dtype {param.dtype} does not match request dtype {request.dtype}")
            if device_kind(str(param.device)) != device_kind(request.device):
                raise ValueError(f"model is on {param.device}, request says {request.device}")
            seed_everything(request.seed)
            hooked = HookedModel(model)
            for prompt, loci in todo.items():
                ids = tokenizer(prompt, return_tensors="pt",
                                add_special_tokens=request.add_special_tokens)["input_ids"]
                if ids.shape[1] == 0:
                    raise ValueError(f"prompt {prompt!r} tokenizes to nothing")
                acts, _ = hooked.run(ids.to(param.device), read=loci) if loci else ({}, None)
                new = {name: t[0].to("cpu").contiguous() for name, t in acts.items()}
                new[INPUT_IDS] = ids[0].to("cpu")
                self._merge_shard(request.shard_key(prompt), new)
        digest = self._digest(request)
        path = self._run_path(request.key())
        path.parent.mkdir(parents=True, exist_ok=True)
        import transformers

        run = {
            "key": request.key(), "cache_version": CACHE_VERSION,
            "model": request.model.model_dump(), "dtype": request.dtype,
            "device": device_kind(request.device), "seed": request.seed,
            "add_special_tokens": request.add_special_tokens,
            "prompts": list(request.prompts),
            "loci": [locus.model_dump(mode="json") for locus in request.loci],
            "shards": [request.shard_key(p) for p in request.prompts],
            "activations_sha256": digest,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        }
        _atomic_write(path, (json.dumps(run, indent=1, sort_keys=True) + "\n").encode())
        return ActivationResult(request=request, key=request.key(), hit=not todo,
                                forward_passes=len(todo), activations_sha256=digest, path=path,
                                _cache=self)

    def _merge_shard(self, shard_key: str, new: dict[str, torch.Tensor]) -> None:
        path = self._shard_path(shard_key)
        merged = load_file(str(path)) if path.exists() else {}
        merged.update(new)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        save_file(merged, str(tmp))
        os.replace(tmp, path)


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)

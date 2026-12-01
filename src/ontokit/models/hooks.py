"""Hook points for reading and writing activations in decoder-only HF models.

One abstraction serves both the activation cache (reads) and interventions (writes), so
P1's steering operators use exactly the sites the cache reads from.

Sites, for layer `i` of a Llama-style decoder (`model.model.layers[i]`):

    resid_pre    input to the layer
    attn_z       one head's output before the attention output projection `o_proj`
                 (shape d_head); head-level probes and ITI act here (beliefs-in-heads#11)
    attn_out     output of the attention module (after `o_proj`)
    resid_mid    residual stream after the attention update, before the MLP
    mlp_out      output of the MLP module
    resid_post   output of the layer
    embed        output of the token embedding (no layer)
    logits       the model's output logits (no layer; read only)

Architecture notes, verified by the invariants in tests/ontokit/test_hooks.py:

- **Llama**: resid_mid = resid_pre + attn_out and resid_post = resid_mid + mlp_out.
- **Gemma-2** normalizes each sublayer's output before adding it, so
  resid_mid = resid_pre + post_attention_layernorm(attn_out), and likewise for the MLP.
  `attn_out` and `mlp_out` are the module outputs *before* that norm; they are not the
  residual-stream contributions. Gemma-2 scales embeddings by sqrt(d_model) inside its
  embedding module (transformers 5), so `embed` is the scaled value and equals
  resid_pre at layer 0. It also soft-caps its logits; `logits` is the capped value the
  model returns.

Positions are plain indices into the sequence, so pass unpadded sequences (or left-pad
if you only use `last`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ..ir.schema import Locus

EditFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Arch:
    """Where the sites are in one model family."""

    model_type: str
    resid_mid_norm: str  # the module whose *input* is resid_mid


ARCHS = {
    "llama": Arch("llama", resid_mid_norm="post_attention_layernorm"),
    "gemma2": Arch("gemma2", resid_mid_norm="pre_feedforward_layernorm"),
}


class HookError(ValueError):
    pass


def _select(x: torch.Tensor, position) -> torch.Tensor:
    """Pick token position(s) from (batch, seq, ...)."""
    if position == "all":
        return x
    if position == "last":
        return x[:, -1]
    if position == "first":
        return x[:, 0]
    if position == "mean":
        return x.mean(dim=1)
    if not -x.shape[1] <= position < x.shape[1]:
        raise HookError(f"token position {position} is outside a sequence of length {x.shape[1]}")
    return x[:, position]


def _assign(x: torch.Tensor, position, value: torch.Tensor) -> None:
    if position == "all":
        x[...] = value
    elif position == "last":
        x[:, -1] = value
    elif position == "first":
        x[:, 0] = value
    else:
        x[:, position] = value


class HookedModel:
    """Wraps a causal LM and runs forward passes with reads and writes at `Locus` sites."""

    def __init__(self, model: nn.Module):
        model_type = getattr(model.config, "model_type", None)
        if model_type not in ARCHS:
            raise HookError(f"unsupported model_type {model_type!r}; supported: {sorted(ARCHS)}")
        self.model = model
        self.arch = ARCHS[model_type]
        self.base = getattr(model, "model", model)
        self.n_layers = len(self.base.layers)
        self.n_heads = model.config.num_attention_heads

    # ---------------------------------------------------------------- resolving

    def check(self, locus: Locus, *, writing: bool = False) -> None:
        if locus.basis != "model":
            raise HookError(f"basis {locus.basis!r} needs a feature dictionary (not in P0)")
        layers = [] if locus.layer is None else (
            list(range(locus.layer[0], locus.layer[1] + 1)) if isinstance(locus.layer, tuple)
            else [locus.layer])
        if isinstance(locus.layer, tuple) and not writing:
            raise HookError("reads take a single layer; expand a layer range into loci first")
        if any(layer >= self.n_layers for layer in layers):
            raise HookError(f"layer {locus.layer} out of range (model has {self.n_layers} layers)")
        if locus.head is not None and locus.head >= self.n_heads:
            raise HookError(f"head {locus.head} out of range (model has {self.n_heads} heads)")
        if writing and locus.site == "logits":
            raise HookError("logits cannot be written; intervene upstream")
        if writing and locus.token_position == "mean":
            raise HookError("cannot write at token_position 'mean'")

    def _module(self, site: str, layer: int | None) -> tuple[nn.Module, str]:
        """The module to hook and whether the site is its input (`pre`) or output (`post`)."""
        if site == "embed":
            return self.base.embed_tokens, "post"
        block = self.base.layers[layer]
        return {
            "resid_pre": (block, "pre"),
            "resid_post": (block, "post"),
            "resid_mid": (getattr(block, self.arch.resid_mid_norm), "pre"),
            "attn_z": (block.self_attn.o_proj, "pre"),
            "attn_out": (block.self_attn, "post"),
            "mlp_out": (block.mlp, "post"),
        }[site]

    # ------------------------------------------------------------------ running

    @torch.no_grad()
    def run(self, input_ids: torch.Tensor, *, read: Sequence[Locus] = (),
            write: Mapping[Locus, EditFn] | None = None) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """One forward pass. Returns (`{locus.key(): tensor}`, logits).

        `read` values are detached copies with the token position already selected:
        shape (batch, width), or (batch, seq, width) for position `all`.

        `write` maps a locus to a function that receives the activation at that locus
        (same shapes) and returns its replacement. A layer range applies the function at
        every layer in the range. Writes happen before reads at the same site, so a read
        sees the edited value.
        """
        write = dict(write or {})
        for locus in read:
            self.check(locus)
        plans: dict[tuple[str, int | None], dict[str, list]] = {}
        for locus, fn in write.items():
            self.check(locus, writing=True)
            layers = (range(locus.layer[0], locus.layer[1] + 1) if isinstance(locus.layer, tuple)
                      else [locus.layer])
            for layer in layers:
                plans.setdefault((locus.site, layer), {"read": [], "write": []})["write"].append((locus, fn))
        logits_reads = [locus for locus in read if locus.site == "logits"]
        for locus in read:
            if locus.site != "logits":
                plans.setdefault((locus.site, locus.layer), {"read": [], "write": []})["read"].append(locus)

        out: dict[str, torch.Tensor] = {}

        def process(x: torch.Tensor, plan: dict[str, list]) -> torch.Tensor | None:
            """Apply writes then reads to the site tensor; return it if it was changed."""
            changed = False
            for locus, fn in plan["write"]:
                if not changed:
                    x, changed = x.clone(), True
                view = self._heads(x)[:, :, locus.head] if locus.site == "attn_z" else x
                current = _select(view, locus.token_position)
                new = fn(current)
                if new.shape != current.shape:
                    raise HookError(f"edit at {locus.key()} returned shape {tuple(new.shape)}, "
                                    f"expected {tuple(current.shape)}")
                _assign(view, locus.token_position, new.to(view.dtype))
            for locus in plan["read"]:
                view = self._heads(x)[:, :, locus.head] if locus.site == "attn_z" else x
                out[locus.key()] = _select(view, locus.token_position).detach().clone()
            return x if changed else None

        handles = []
        try:
            for (site, layer), plan in plans.items():
                module, when = self._module(site, layer)
                if when == "pre":
                    def pre_hook(_module, args, kwargs, plan=plan):
                        if args:
                            new = process(args[0], plan)
                            return None if new is None else ((new, *args[1:]), kwargs)
                        new = process(kwargs["hidden_states"], plan)
                        return None if new is None else (args, {**kwargs, "hidden_states": new})
                    handles.append(module.register_forward_pre_hook(pre_hook, with_kwargs=True))
                else:
                    def post_hook(_module, _args, output, plan=plan):
                        if isinstance(output, tuple):
                            new = process(output[0], plan)
                            return None if new is None else (new, *output[1:])
                        return process(output, plan)
                    handles.append(module.register_forward_hook(post_hook))
            logits = self.model(input_ids=input_ids).logits
        finally:
            for h in handles:
                h.remove()
        for locus in logits_reads:
            out[locus.key()] = _select(logits, locus.token_position).detach().clone()
        return out, logits

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """View the `o_proj` input (batch, seq, heads * d_head) as (batch, seq, heads, d_head)."""
        return x.view(*x.shape[:2], self.n_heads, x.shape[-1] // self.n_heads)

    def unembedding(self, token_ids: Sequence[int] | None = None) -> torch.Tensor:
        """Rows of the unembedding matrix (the output-embedding vectors gamma(y) of
        lrh-geometry#7), for the given token ids or the whole vocabulary. The causal
        inner product is built from their covariance (lrh-geometry#14)."""
        w = self.model.get_output_embeddings().weight.detach()
        return w.clone() if token_ids is None else w[list(token_ids)].clone()

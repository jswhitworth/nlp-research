"""Tiny randomly initialised models and a word-level tokenizer, built locally.

For tests and smoke runs of the hook and cache code without downloading anything. The
weights are random, so activations carry no linguistic meaning: results on these models
check plumbing, never a scientific claim.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from ..ir.schema import ModelRef, sha256_hex

TINY = ("llama", "gemma2")


def tiny_model(kind: str = "llama", *, vocab_size: int = 64, seed: int = 0):
    """A 3-layer, 32-wide, 4-head random model of the given architecture, in eval mode."""
    from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM

    common = dict(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(seed)
    if kind == "llama":
        model = LlamaForCausalLM(LlamaConfig(**common))
    elif kind == "gemma2":
        model = Gemma2ForCausalLM(Gemma2Config(**common, head_dim=8, query_pre_attn_scalar=8,
                                               sliding_window=16))
    else:
        raise ValueError(f"unknown tiny model {kind!r}; expected one of {TINY}")
    return model.eval()


def word_tokenizer(words: Iterable[str]):
    """A whitespace word-level tokenizer over `words` that prepends `<bos>`."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for w in sorted({part for word in words for part in word.split()}):
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<bos>",
                                   eos_token="<eos>", unk_token="<unk>")


def weights_fingerprint(model) -> str:
    """sha256 over a model's parameter names, shapes, dtypes and values. Used as the
    pinned `revision` of a model that has no hub commit."""
    import hashlib

    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def tiny_ref(kind: str, model, tokenizer) -> ModelRef:
    """A `ModelRef` for a local model: the revision pins the weights and the vocabulary."""
    vocab = sha256_hex(repr(sorted(tokenizer.get_vocab().items())))
    return ModelRef(id=f"ontokit/tiny-{kind}", revision=sha256_hex(weights_fingerprint(model) + vocab)[:40])

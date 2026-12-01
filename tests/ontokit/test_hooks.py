"""Hook points on tiny random Llama and Gemma-2 models (built in-process, no downloads)."""

import pytest

pytestmark = pytest.mark.models
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from ontokit.ir import Locus  # noqa: E402
from ontokit.models.hooks import HookedModel, HookError  # noqa: E402
from ontokit.models.tiny import TINY, tiny_model, weights_fingerprint  # noqa: E402

IDS = torch.tensor([[1, 7, 9, 4, 12]])
N_LAYERS, N_HEADS, WIDTH, D_HEAD, VOCAB = 3, 4, 32, 8, 64


def L(site, layer=None, head=None, pos="all"):
    return Locus(site=site, layer=layer, head=head, token_position=pos)


@pytest.fixture(params=TINY)
def hooked(request):
    return HookedModel(tiny_model(request.param, seed=0))


def read_all(hooked):
    loci = [L(site, i) for i in range(N_LAYERS)
            for site in ("resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out")]
    loci += [L("attn_z", i, h) for i in range(N_LAYERS) for h in range(N_HEADS)]
    loci += [L("embed"), L("logits")]
    out, logits = hooked.run(IDS, read=loci)
    return (lambda site, layer=None, head=None: out[L(site, layer, head).key()]), logits


def test_shapes(hooked):
    get, logits = read_all(hooked)
    assert get("resid_post", 0).shape == (1, 5, WIDTH)
    assert get("attn_z", 1, 2).shape == (1, 5, D_HEAD)
    assert get("logits").shape == logits.shape == (1, 5, VOCAB)
    out, _ = hooked.run(IDS, read=[L("resid_post", 1, pos="last"), L("resid_post", 1, pos=0),
                                   L("resid_post", 1, pos="mean"), L("attn_z", 2, 3, pos=-2)])
    full = get("resid_post", 1)
    assert torch.equal(out[L("resid_post", 1, pos="last").key()], full[:, -1])
    assert torch.equal(out[L("resid_post", 1, pos=0).key()], full[:, 0])
    assert torch.allclose(out[L("resid_post", 1, pos="mean").key()], full.mean(1))
    assert out[L("attn_z", 2, 3, pos=-2).key()].shape == (1, D_HEAD)


def test_sites_satisfy_the_architecture_identities(hooked):
    """The sites are where the docstring says they are: each layer's pieces add up."""
    get, logits = read_all(hooked)
    close = lambda a, b: torch.allclose(a, b, atol=1e-5)  # noqa: E731
    assert torch.equal(get("embed"), get("resid_pre", 0))
    assert torch.equal(get("logits"), logits)
    for i in range(N_LAYERS):
        block = hooked.base.layers[i]
        if i + 1 < N_LAYERS:
            assert torch.equal(get("resid_post", i), get("resid_pre", i + 1))
        z = torch.cat([get("attn_z", i, h) for h in range(N_HEADS)], dim=-1)
        assert close(block.self_attn.o_proj(z), get("attn_out", i))
        if hooked.arch.model_type == "llama":
            attn_update, mlp_update = get("attn_out", i), get("mlp_out", i)
        else:  # Gemma-2 normalizes each sublayer's output before adding it
            attn_update = block.post_attention_layernorm(get("attn_out", i))
            mlp_update = block.post_feedforward_layernorm(get("mlp_out", i))
        assert close(get("resid_pre", i) + attn_update, get("resid_mid", i))
        assert close(get("resid_mid", i) + mlp_update, get("resid_post", i))


def test_reads_do_not_change_the_forward_pass_and_leave_no_hooks(hooked):
    plain = hooked.model(input_ids=IDS).logits
    _, logits = read_all(hooked)
    assert torch.equal(plain, logits)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in hooked.model.modules())
    assert torch.equal(hooked.model(input_ids=IDS).logits, plain)


def test_writes(hooked):
    _, base = hooked.run(IDS)
    _, same = hooked.run(IDS, write={L("resid_post", 1, pos="last"): lambda x: x})
    assert torch.equal(same, base)

    # Adding at the last token changes only the last position (causal attention).
    _, steered = hooked.run(IDS, write={L("resid_post", (0, 1), pos="last"): lambda x: x + 1.0})
    assert torch.equal(steered[:, :-1], base[:, :-1]) and not torch.equal(steered[:, -1], base[:, -1])
    # ... and adding at the first token changes later positions too.
    _, early = hooked.run(IDS, write={L("resid_pre", 0, pos="first"): lambda x: x + 1.0})
    assert not torch.equal(early[:, -1], base[:, -1])

    # A read at a written site sees the edit; ablating a head changes the attention output.
    z, out = L("attn_z", 1, 2), L("attn_out", 1)
    before, _ = hooked.run(IDS, read=[z, out])
    after, _ = hooked.run(IDS, read=[z, out], write={z: torch.zeros_like})
    assert before[z.key()].abs().sum() > 0 and after[z.key()].abs().sum() == 0
    assert not torch.equal(after[out.key()], before[out.key()])
    untouched = L("attn_z", 1, 0)
    assert torch.equal(hooked.run(IDS, read=[untouched], write={z: torch.zeros_like})[0][untouched.key()],
                       hooked.run(IDS, read=[untouched])[0][untouched.key()])

    # Replacing the embedding output with another token's embedding equals feeding that token.
    other = IDS.clone()
    other[0, 2] = 20
    emb = hooked.run(other, read=[L("embed")])[0][L("embed").key()]
    _, patched = hooked.run(IDS, write={L("embed"): lambda x: emb})
    assert torch.allclose(patched, hooked.run(other)[1], atol=1e-6)


def test_errors(hooked):
    for locus, kw, message in [
        (L("resid_post", 9), {}, "out of range"),
        (L("attn_z", 0, 9), {}, "out of range"),
        (L("resid_post", (0, 1)), {}, "single layer"),
        (Locus(site="resid_post", layer=0, basis="sae:x"), {}, "feature dictionary"),
        (L("resid_post", 0, pos=99), {}, "outside a sequence"),
    ]:
        with pytest.raises(HookError, match=message):
            hooked.run(IDS, read=[locus], **kw)
    with pytest.raises(HookError, match="cannot be written"):
        hooked.run(IDS, write={L("logits"): lambda x: x})
    with pytest.raises(HookError, match="mean"):
        hooked.run(IDS, write={L("resid_post", 0, pos="mean"): lambda x: x})
    with pytest.raises(HookError, match="returned shape"):
        hooked.run(IDS, write={L("resid_post", 0): lambda x: x[:, :1]})
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in hooked.model.modules())


def test_unsupported_architecture():
    from transformers import GPT2Config, GPT2LMHeadModel

    with pytest.raises(HookError, match="unsupported model_type 'gpt2'"):
        HookedModel(GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=8, vocab_size=16)))


def test_unembedding(hooked):
    w = hooked.unembedding()
    assert w.shape == (VOCAB, WIDTH)
    assert torch.equal(hooked.unembedding([3, 5]), w[[3, 5]])


def test_tiny_models_are_seeded():
    assert weights_fingerprint(tiny_model("llama", seed=0)) == weights_fingerprint(tiny_model("llama", seed=0))
    assert weights_fingerprint(tiny_model("llama", seed=0)) != weights_fingerprint(tiny_model("llama", seed=1))
    assert weights_fingerprint(tiny_model("llama", seed=0)) != weights_fingerprint(tiny_model("gemma2", seed=0))

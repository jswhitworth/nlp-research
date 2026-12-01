"""P0 exit criterion: activations for a tiny model are reproducible by hash, and a second
run is a cache hit. Models are built in-process from a random config: no download, no GPU."""

import dataclasses
import json

import pytest

pytestmark = pytest.mark.models
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from ontokit.ir import Locus, ModelRef  # noqa: E402
from ontokit.models import devices  # noqa: E402
from ontokit.models.cache import ActivationCache, ActivationRequest  # noqa: E402
from ontokit.models.hooks import HookedModel  # noqa: E402
from ontokit.models.tiny import TINY, tiny_model, tiny_ref, word_tokenizer  # noqa: E402

PROMPTS = ("cat", "lion", "tiger", "big cat")
LOCI = (Locus(site="resid_post", layer=1), Locus(site="attn_z", layer=2, head=1),
        Locus(site="mlp_out", layer=0, token_position="all"), Locus(site="logits"))


@pytest.fixture(params=TINY)
def setup(request):
    tokenizer = word_tokenizer(PROMPTS + ("leopard",))
    model = tiny_model(request.param, vocab_size=len(tokenizer), seed=0)
    ref = tiny_ref(request.param, model, tokenizer)
    return model, tokenizer, ActivationRequest(model=ref, prompts=PROMPTS, loci=LOCI)


@pytest.fixture
def forward_passes(monkeypatch):
    """Counts real forward passes, so a hit is shown to run none."""
    calls = []
    original = HookedModel.run

    def counting(self, input_ids, **kw):
        calls.append(input_ids.shape)
        return original(self, input_ids, **kw)

    monkeypatch.setattr(HookedModel, "run", counting)
    return calls


def test_second_run_is_a_cache_hit(setup, forward_passes, tmp_path):
    model, tokenizer, request = setup
    cache = ActivationCache(tmp_path / "acts")
    assert cache.lookup(request) is None

    first = cache.get_or_compute(request, model, tokenizer)
    assert not first.hit and first.forward_passes == len(PROMPTS) == len(forward_passes)

    second = cache.get_or_compute(request, model, tokenizer)
    assert second.hit and second.forward_passes == 0
    assert len(forward_passes) == len(PROMPTS)  # no forward pass ran
    assert second.key == first.key == request.key()
    assert second.activations_sha256 == first.activations_sha256
    for locus in LOCI:
        for a, b in zip(first.get(locus), second.get(locus)):
            assert torch.equal(a, b)

    # A hit needs neither the model nor the tokenizer.
    assert ActivationCache(tmp_path / "acts").get_or_compute(request, None, None).hit


def test_activations_are_reproducible_by_hash(setup, tmp_path):
    """A fresh cache and a freshly built model give the same key and the same bytes."""
    model, tokenizer, request = setup
    a = ActivationCache(tmp_path / "a").get_or_compute(request, model, tokenizer)
    kind = request.model.id.removeprefix("ontokit/tiny-")
    rebuilt = tiny_model(kind, vocab_size=len(tokenizer), seed=0)
    assert tiny_ref(kind, rebuilt, tokenizer) == request.model
    b = ActivationCache(tmp_path / "b").get_or_compute(request, rebuilt, tokenizer)
    assert a.key == b.key and a.activations_sha256 == b.activations_sha256
    assert not b.hit
    for locus in LOCI:
        for x, y in zip(a.get(locus), b.get(locus)):
            assert torch.equal(x, y)

    # Different weights are a different revision, hence a different key and different values.
    other = tiny_model(kind, vocab_size=len(tokenizer), seed=1)
    other_request = dataclasses.replace(request, model=tiny_ref(kind, other, tokenizer))
    c = ActivationCache(tmp_path / "a").get_or_compute(other_request, other, tokenizer)
    assert c.key != a.key and c.activations_sha256 != a.activations_sha256 and not c.hit


def test_cached_values_match_a_direct_forward_pass(setup, tmp_path):
    model, tokenizer, request = setup
    result = ActivationCache(tmp_path).get_or_compute(request, model, tokenizer)
    hooked = HookedModel(model)
    for i, prompt in enumerate(PROMPTS):
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
        assert ids[0, 0].item() == tokenizer.bos_token_id
        assert torch.equal(result.input_ids()[i], ids[0])
        direct, _ = hooked.run(ids, read=LOCI)
        for locus in LOCI:
            assert torch.equal(result.get(locus)[i], direct[locus.key()][0])
    assert result.stack(LOCI[0]).shape == (4, 32)
    assert result.stack(LOCI[1]).shape == (4, 8)
    assert [t.shape[0] for t in result.get(LOCI[2])] == [2, 2, 2, 3]  # <bos> + words
    assert result.stack(LOCI[3]).shape == (4, len(tokenizer))


def test_key_covers_every_part_of_the_request(setup):
    _, _, request = setup
    base = request.key()
    assert base == dataclasses.replace(request).key() and len(base) == 64
    variants = [
        dataclasses.replace(request, model=ModelRef(id="other/model", revision=request.model.revision)),
        dataclasses.replace(request, model=ModelRef(id=request.model.id, revision="f" * 40)),
        dataclasses.replace(request, prompts=PROMPTS[:-1]),
        dataclasses.replace(request, prompts=PROMPTS[::-1]),
        dataclasses.replace(request, loci=LOCI[:-1]),
        dataclasses.replace(request, loci=(*LOCI[:-1], Locus(site="logits", token_position="first"))),
        dataclasses.replace(request, dtype="float64"),
        dataclasses.replace(request, seed=1),
        dataclasses.replace(request, device="mps"),
        dataclasses.replace(request, add_special_tokens=False),
    ]
    keys = {v.key() for v in variants}
    assert len(keys) == len(variants) and base not in keys
    assert dataclasses.replace(request, device="cuda:1").key() == dataclasses.replace(request, device="cuda:0").key()
    with pytest.raises(ValueError, match="distinct"):
        dataclasses.replace(request, loci=(LOCI[0], LOCI[0]))
    with pytest.raises(ValueError, match="at least one"):
        dataclasses.replace(request, prompts=())


def test_new_prompts_and_loci_reuse_existing_shards(setup, forward_passes, tmp_path):
    model, tokenizer, request = setup
    cache = ActivationCache(tmp_path)
    first = cache.get_or_compute(request, model, tokenizer)
    forward_passes.clear()

    more_prompts = dataclasses.replace(request, prompts=(*PROMPTS, "leopard", "cat"))
    r = cache.get_or_compute(more_prompts, model, tokenizer)
    assert not r.hit and r.forward_passes == 1 == len(forward_passes)  # only "leopard"
    assert torch.equal(r.stack(LOCI[0])[:4], first.stack(LOCI[0]))
    assert torch.equal(r.get(LOCI[0])[5], r.get(LOCI[0])[0])  # the duplicate prompt

    extra = Locus(site="resid_pre", layer=0)
    more_loci = dataclasses.replace(request, loci=(*LOCI, extra))
    r2 = cache.get_or_compute(more_loci, model, tokenizer)
    assert r2.forward_passes == len(PROMPTS) and r2.stack(extra).shape == (4, 32)
    assert torch.equal(r2.stack(LOCI[0]), first.stack(LOCI[0]))  # earlier tensors kept
    assert cache.get_or_compute(request, model, tokenizer).hit   # the original run still hits

    subset = dataclasses.replace(request, prompts=PROMPTS[:2], loci=LOCI[:1])
    forward_passes.clear()
    r3 = cache.get_or_compute(subset, model, tokenizer)
    assert r3.hit and not forward_passes and r3.key != first.key  # new run, nothing to compute


def test_run_file_records_the_request(setup, tmp_path):
    model, tokenizer, request = setup
    result = ActivationCache(tmp_path).get_or_compute(request, model, tokenizer)
    run = json.loads(result.path.read_text())
    assert run["key"] == request.key() and run["prompts"] == list(PROMPTS)
    assert run["model"] == {"id": request.model.id, "revision": request.model.revision}
    assert run["device"] == "cpu" and run["dtype"] == "float32" and run["seed"] == 0
    assert run["versions"]["torch"] == torch.__version__ and len(run["shards"]) == 4
    assert [Locus.model_validate(l) for l in run["loci"]] == list(LOCI)


def test_request_must_match_the_model(setup, tmp_path):
    model, tokenizer, request = setup
    cache = ActivationCache(tmp_path)
    with pytest.raises(ValueError, match="dtype"):
        cache.get_or_compute(dataclasses.replace(request, dtype="float64"), model, tokenizer)
    with pytest.raises(ValueError, match="request says"):
        cache.get_or_compute(dataclasses.replace(request, device="cuda"), model, tokenizer)
    double = cache.get_or_compute(dataclasses.replace(request, dtype="float64"), model.double(), tokenizer)
    assert double.stack(LOCI[0]).dtype == torch.float64


def test_default_cache_location_is_under_the_data_dir(data_dir):
    assert ActivationCache().root == data_dir / "cache" / "activations"


# ------------------------------------------------------------------------ devices


@pytest.mark.parametrize("cuda, mps, expected", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_auto_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert devices.resolve_device("auto") == expected
    assert devices.resolve_device("cpu") == "cpu"


def test_explicit_devices_are_checked(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert devices.resolve_device("mps") == "mps"
    with pytest.raises(RuntimeError, match="not available"):
        devices.resolve_device("cuda:0")
    with pytest.raises(ValueError, match="unknown device"):
        devices.resolve_device("tpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert devices.resolve_device("cuda:1") == "cuda:1" and devices.device_kind("cuda:1") == "cuda"


def test_dtype_resolution():
    assert devices.resolve_dtype("auto", "cpu") == "float32"
    assert devices.resolve_dtype("auto", "mps") == "float32"
    assert devices.resolve_dtype("auto", "cuda:0") == "bfloat16"
    assert devices.resolve_dtype("float16", "cuda") == "float16"
    assert devices.torch_dtype("bfloat16") is torch.bfloat16
    with pytest.raises(ValueError, match="unknown dtype"):
        devices.resolve_dtype("int8")
    with pytest.raises(ValueError, match="float64"):
        devices.resolve_dtype("float64", "mps")


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_cache_on_accelerator_if_present(device, tmp_path):
    """Runs only where the backend exists; the cpu path is covered above."""
    if not devices.available_devices()[device]:
        pytest.skip(f"{device} not available here")
    tokenizer = word_tokenizer(PROMPTS)
    model = tiny_model("llama", vocab_size=len(tokenizer), seed=0)
    ref = tiny_ref("llama", model, tokenizer)
    request = ActivationRequest(model=ref, prompts=PROMPTS, loci=LOCI, device=device)
    cache = ActivationCache(tmp_path)
    first = cache.get_or_compute(request, model.to(device), tokenizer)
    assert not first.hit and cache.get_or_compute(request, model, tokenizer).hit
    assert first.key != dataclasses.replace(request, device="cpu").key()
    cpu = ActivationCache(tmp_path / "cpu").get_or_compute(
        dataclasses.replace(request, device="cpu"), model.to("cpu"), tokenizer)
    assert torch.allclose(first.stack(LOCI[0]), cpu.stack(LOCI[0]), atol=1e-4)


def test_model_registry_pins_the_default_models():
    from ontokit.models.loading import registry, resolve_model

    reg = registry()
    assert set(reg) == {"gemma-2-2b", "llama-3.1-8b"}
    assert all(len(e["revision"]) == 40 and e["gated"] for e in reg.values())
    assert resolve_model("gemma-2-2b").id == "google/gemma-2-2b"
    assert resolve_model("meta-llama/Llama-3.1-8B") == resolve_model("llama-3.1-8b")
    assert resolve_model("org/other", "a" * 40).revision == "a" * 40
    with pytest.raises(ValueError, match="pass --revision"):
        resolve_model("org/other")

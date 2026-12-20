"""Correctness of the executor against Hugging Face transformers (the reference implementation).

All exactness checks run in float32 on the CPU, where the only differences left are floating-point
summation order, so a real bug (wrong RoPE layout, missing bias, bad mask) shows up as a large error.
"""

import pytest
import torch

from nanoengine.generate import generate
from nanoengine.model import Qwen2
from nanoengine.weights import download

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [
    [151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198],  # chat: "What is the capital of France?"
    [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13],  # "The quick brown fox jumps over the lazy dog."
    [750, 75698, 1445, 982, 262, 421, 308, 366, 220, 17, 25],  # "def fibonacci(n):\n    if n < 2:"
]


@pytest.fixture(scope="module")
def ours():
    return Qwen2.from_pretrained(REPO, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def ref():
    transformers = pytest.importorskip("transformers")
    m = transformers.AutoModelForCausalLM.from_pretrained(download(REPO), dtype=torch.float32, attn_implementation="eager")
    return m.eval()


def _ref_logits(ref, ids):
    with torch.no_grad():
        return ref(torch.tensor([ids])).logits[0]


@pytest.mark.parametrize("ids", PROMPTS)
def test_prefill_logits_match_transformers(ours, ref, ids):
    got = ours.forward(torch.tensor([ids]), ours.new_cache(1, len(ids)))[0]
    want = _ref_logits(ref, ids)
    assert (got - want).abs().max() < 2e-3  # logits are O(10); fp32 summation-order noise is ~1e-4
    assert torch.equal(got.argmax(-1), want.argmax(-1))


def test_cached_decoding_equals_full_recompute(ours):
    ids = PROMPTS[0] + [785, 6722, 315, 9625, 374, 12095]  # + "The capital of France is Paris"
    cache = ours.new_cache(1, len(ids))
    steps = [ours.forward(torch.tensor([ids[:8]]), cache)[0]]
    for t in ids[8:]:  # then one token at a time, reading earlier tokens' K/V from the cache
        steps.append(ours.forward(torch.tensor([[t]]), cache)[0])
    incremental = torch.cat(steps)
    full = ours.forward(torch.tensor([ids]), ours.new_cache(1, len(ids)))[0]
    assert (incremental - full).abs().max() < 1e-3


def test_left_padded_batch_equals_running_each_prompt_alone(ours):
    batched = generate(ours, PROMPTS, max_new_tokens=12).tokens
    alone = [generate(ours, [p], max_new_tokens=12).tokens[0] for p in PROMPTS]
    assert batched == alone


def test_greedy_generation_matches_transformers(ours, ref):
    for ids in PROMPTS:
        # repetition_penalty=1.0 matters: the model's generation_config.json sets 1.1, and transformers applies
        # it even with do_sample=False, so its default "greedy" is not plain argmax decoding.
        want = ref.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False, repetition_penalty=1.0,
                            attention_mask=torch.ones(1, len(ids), dtype=torch.long), pad_token_id=151643,
                            eos_token_id=None)[0, len(ids):].tolist()
        assert generate(ours, [ids], max_new_tokens=24).tokens[0] == want


def test_kv_bytes_per_token():
    from nanoengine.model import Config

    cfg = Config.from_file(download(REPO) / "config.json")
    # 24 layers x 2 (K,V) x 2 KV heads x 64 dims x 2 bytes: GQA makes this 7x smaller than 14 full heads.
    assert cfg.kv_bytes_per_token(torch.bfloat16) == 24 * 2 * 2 * 64 * 2 == 12_288


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_mps_bf16_is_as_accurate_as_the_reference_in_bf16(ours):
    """bf16 keeps ~3 significant digits, so it can't match fp32 exactly. The bar: our bf16 on the Apple GPU must
    stay as close to fp32 as transformers' own bf16 model does (which drops to ~0.983 cosine on the first token)."""
    transformers = pytest.importorskip("transformers")
    ids = PROMPTS[0] + PROMPTS[1] + PROMPTS[2]
    exact = ours.forward(torch.tensor([ids]), ours.new_cache(1, len(ids)))[0]
    gpu = Qwen2.from_pretrained(REPO, device="mps", dtype=torch.bfloat16)
    mine = gpu.forward(torch.tensor([ids]), gpu.new_cache(1, len(ids)))[0].float().cpu()
    ref16 = transformers.AutoModelForCausalLM.from_pretrained(download(REPO), dtype=torch.bfloat16, attn_implementation="eager")
    with torch.no_grad():
        theirs = ref16(torch.tensor([ids])).logits[0].float()
    cos = torch.nn.functional.cosine_similarity
    assert cos(mine, exact, dim=-1).min() >= cos(theirs, exact, dim=-1).min() - 0.005
    agree = lambda x: (x.argmax(-1) == exact.argmax(-1)).float().mean()  # noqa: E731
    assert agree(mine) >= agree(theirs) - 0.05

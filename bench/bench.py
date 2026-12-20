"""Where does the time go in the executor? Measured on this machine's GPU (MPS) in bf16.

1. Hardware ceilings, measured: memory bandwidth (big tensor copy) and matmul throughput (big bf16 GEMM).
2. Decode step time vs batch size, against a roofline built from those ceilings:
       memory time  = (weight bytes + KV bytes read) / bandwidth
       compute time = 2 x params x batch / matmul throughput
   so we can see when decode is overhead-, memory- or compute-bound.
3. Prefill throughput vs prompt length.
4. The same decode and prefill measured on Hugging Face transformers, as a sanity baseline.
5. Static batching on 32 real chat prompts: wasted decode slots and reserved-but-unused KV cache.
Writes results/bench.json and results/*.png.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bpetok.tokenizer import Tokenizer  # noqa: E402
from nanoengine.generate import generate  # noqa: E402
from nanoengine.model import Qwen2  # noqa: E402
from nanoengine.weights import download  # noqa: E402

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
DEV, DT = "mps", torch.bfloat16
EOS = {151645, 151643}
QUESTIONS = [
    "What is 17 * 23?", "Name the capital of Japan.", "Translate 'good morning' into French.",
    "Explain what a hash map is.", "Write a haiku about the ocean.", "Is 97 a prime number? Answer yes or no.",
    "Give three tips for writing clean code.", "What does HTTP stand for?", "Summarise the plot of Romeo and Juliet.",
    "Write a Python function that reverses a string.", "Why is the sky blue?", "What year did World War II end?",
    "List the planets in the solar system.", "What is the difference between TCP and UDP?", "Say hello.",
    "Explain gradient descent to a ten-year-old.", "What is the boiling point of water in Fahrenheit?",
    "Write a SQL query that counts rows in a table called users.", "Describe a cat in one sentence.",
    "What are the main causes of inflation?", "Convert 5 kilometres to miles.", "What is recursion? Give an example.",
    "Who wrote Pride and Prejudice?", "Explain how a vaccine works.", "Give me a word that rhymes with 'light'.",
    "What is the time complexity of binary search?", "Write a short motivational quote.",
    "Explain the difference between a process and a thread.", "What is 2 to the power of 10?",
    "Describe the water cycle.", "What is the largest mammal?", "Explain what an API is, with an example.",
]


def sync():
    torch.mps.synchronize()


def timed(fn, reps=10, warmup=3) -> float:
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def hardware() -> dict:
    x = torch.empty(512 * 2**20, dtype=DT, device=DEV)  # 1 GiB
    y = torch.empty_like(x)
    copy_s = timed(lambda: y.copy_(x))
    bw = 2 * x.nbytes / copy_s  # a copy reads and writes every byte
    n = 4096
    a, b = torch.randn(n, n, dtype=DT, device=DEV), torch.randn(n, n, dtype=DT, device=DEV)
    mm_s = timed(lambda: a @ b)
    del x, y
    # Per-kernel dispatch cost: many tiny ops, where the work itself is negligible.
    t = torch.zeros(8, device=DEV)

    def tiny():
        for _ in range(500):
            t.add_(1)

    launch_us = timed(tiny, reps=5) / 500 * 1e6
    return {"bandwidth_GBps": bw / 1e9, "matmul_TFLOPs": 2 * n**3 / mm_s / 1e12, "launch_us": launch_us}


def decode_sweep(model: Qwen2, ctx: int, batches: list[int]) -> list[dict]:
    rows = []
    for B in batches:
        cache = model.new_cache(B, ctx + 16)
        model.forward(torch.randint(0, 150_000, (B, ctx), device=DEV), cache, last_only=True)
        sync()
        tok = torch.randint(0, 150_000, (B, 1), device=DEV)
        L = cache.length

        def step():
            cache.length = L  # re-run the same decode step without growing the cache
            model.forward(tok, cache, last_only=True)

        s = timed(step)
        rows.append({"batch": B, "ctx": ctx, "step_ms": s * 1000, "tokens_per_s": B / s})
        del cache
        torch.mps.empty_cache()
    return rows


def prefill_sweep(model: Qwen2, lengths: list[int]) -> list[dict]:
    rows = []
    for n in lengths:
        ids = torch.randint(0, 150_000, (1, n), device=DEV)
        s = timed(lambda: model.forward(ids, model.new_cache(1, n), last_only=True), reps=5, warmup=2)
        rows.append({"tokens": n, "ms": s * 1000, "tokens_per_s": n / s})
    return rows


def hf_baseline(path: Path, ctx: int, prefill_len: int) -> dict:
    import transformers

    ref = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=DT, attn_implementation="sdpa").to(DEV).eval()
    out = {}
    with torch.no_grad():
        ids = torch.randint(0, 150_000, (1, prefill_len), device=DEV)
        out["prefill_tokens_per_s"] = prefill_len / timed(lambda: ref(ids, use_cache=False).logits[:, -1], reps=5, warmup=2)
        for B in (1, 16):
            res = ref(torch.randint(0, 150_000, (B, ctx), device=DEV), use_cache=True)
            pkv = res.past_key_values
            tok = torch.randint(0, 150_000, (B, 1), device=DEV)

            def step():
                ref(tok, past_key_values=pkv, use_cache=True)
                pkv.crop(-1)  # drop the token just appended, so every step sees the same context

            out[f"decode_b{B}_step_ms"] = timed(step) * 1000
    del ref
    torch.mps.empty_cache()
    return out


def static_batching(model: Qwen2, tok: Tokenizer, max_new: int) -> dict:
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True)
               for q in QUESTIONS]
    r = generate(model, prompts, max_new, EOS)
    lens = [len(t) for t in r.tokens]
    B, longest = len(prompts), max(len(p) for p in prompts)
    useful = sum(lens)
    row_steps = r.decode_steps * B
    reserved = B * (longest + max_new)
    used = sum(len(p) + n for p, n in zip(prompts, lens))
    return {
        "batch": B, "max_new_tokens": max_new, "output_lengths": lens,
        "wasted_decode_fraction": r.wasted_row_steps / row_steps,
        "useful_tokens_per_s": useful / (r.prefill_s + r.decode_s),
        "kv_reserved_tokens": reserved, "kv_used_tokens": used, "kv_used_fraction": used / reserved,
        "prefill_s": r.prefill_s, "decode_s": r.decode_s,
    }


def main() -> None:
    path = download(REPO)
    tok = Tokenizer.from_file(path / "tokenizer.json", path / "tokenizer_config.json")
    model = Qwen2.from_pretrained(REPO, device=DEV, dtype=DT)
    cfg = model.cfg
    weight_bytes = sum(t.nbytes for L in model.layers for t in L.values()) + model.lm_head.nbytes + model.norm.nbytes
    params = weight_bytes / DT.itemsize
    out = {"hardware": hardware(), "weight_bytes": weight_bytes, "kv_bytes_per_token": cfg.kv_bytes_per_token(DT)}
    hw = out["hardware"]
    print(json.dumps(hw, indent=2), flush=True)

    ctx = 512
    out["decode"] = decode_sweep(model, ctx, [1, 2, 4, 8, 16, 32, 64, 128, 256])
    for r in out["decode"]:
        mem_s = (weight_bytes + r["batch"] * ctx * out["kv_bytes_per_token"]) / (hw["bandwidth_GBps"] * 1e9)
        comp_s = 2 * params * r["batch"] / (hw["matmul_TFLOPs"] * 1e12)
        r.update(memory_floor_ms=mem_s * 1000, compute_floor_ms=comp_s * 1000)
        print(r, flush=True)
    out["prefill"] = prefill_sweep(model, [32, 128, 512, 1024, 2048, 4096])
    print(out["prefill"], flush=True)
    out["static_batching"] = static_batching(model, tok, max_new=256)
    print({k: v for k, v in out["static_batching"].items() if k != "output_lengths"}, flush=True)
    del model
    torch.mps.empty_cache()
    out["hf"] = hf_baseline(path, ctx, 1024)
    print(out["hf"], flush=True)

    Path("results").mkdir(exist_ok=True)
    Path("results/bench.json").write_text(json.dumps(out, indent=2) + "\n")
    plot(out)


def plot(out: dict) -> None:
    d, hw = out["decode"], out["hardware"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    b = [r["batch"] for r in d]
    ax = axes[0]
    ax.plot(b, [r["step_ms"] for r in d], "o-", lw=2.5, color="#1e88e5", label="measured decode step")
    ax.plot(b, [r["memory_floor_ms"] for r in d], "--", color="#e53935", label=f"memory floor ({hw['bandwidth_GBps']:.0f} GB/s)")
    ax.plot(b, [r["compute_floor_ms"] for r in d], ":", color="#43a047", lw=2, label=f"compute floor ({hw['matmul_TFLOPs']:.1f} TFLOP/s)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size (sequences decoding together)")
    ax.set_ylabel("ms per decode step (log)")
    ax.set_title(f"Decode step vs roofline (context {d[0]['ctx']} tokens)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(b, [r["tokens_per_s"] for r in d], "o-", lw=2.5, color="#1e88e5")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel("generated tokens / s (log)")
    ax.set_title("Throughput vs batch size")

    s = out["static_batching"]
    lens = sorted(s["output_lengths"], reverse=True)
    ax = axes[2]
    ax.bar(range(len(lens)), [max(lens)] * len(lens), color="#ffcdd2", label="decode slots held (batch runs to the longest)")
    ax.bar(range(len(lens)), lens, color="#1e88e5", label="tokens actually generated")
    ax.set_xlabel("request (sorted by output length)")
    ax.set_ylabel("decode steps")
    ax.set_title(f"Static batching, 32 prompts: {100 * s['wasted_decode_fraction']:.0f}% of slots wasted")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/bench.png", dpi=130)


if __name__ == "__main__":
    main()

# nano-inference-engine

An LLM inference engine built from scratch, one component at a time, in PyTorch: on an Apple M4 Pro first,
CUDA later. Each component is measured against a reference implementation and a hardware limit before the
next one builds on it.

| # | Component | Where | Status |
|---|---|---|---|
| 1 | Tokenizer, streaming detokenizer, chat templates | [bpe-tokenizer](https://github.com/Pulkit-fearless/bpe-tokenizer) | ✅ byte-exact with Hugging Face |
| 2 | **Model executor** (weights, forward pass, KV cache, static batching) | this repo, [below](#component-2-model-executor) | ✅ |
| 3 | Sampler + structured output | separate repo | next |
| 4 | Paged KV cache + prefix cache | this repo | planned |
| 5 | Scheduler (continuous batching, chunked prefill) | this repo | planned |
| 6 | OpenAI-compatible API server | this repo | planned |
| – | KV-aware routing across engines | [kv-aware-router](https://github.com/Pulkit-fearless/kv-aware-router) | ✅ |

Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache-2.0, downloaded at runtime).

---

## Component 2: model executor

The part that turns token ids into next-token logits, ~300 lines in [`src/nanoengine`](src/nanoengine):

| File | What |
|---|---|
| [`weights.py`](src/nanoengine/weights.py) | downloads the model; reads `.safetensors` directly (8-byte length + JSON header + raw tensors) |
| [`model.py`](src/nanoengine/model.py) | Qwen2 forward pass as plain tensor ops, plus a contiguous KV cache |
| [`generate.py`](src/nanoengine/generate.py) | static-batch greedy generation: the baseline continuous batching will replace |

![bench](results/bench.png)

### Findings

| | Result |
|---|---|
| **Correct** | float32 logits match Hugging Face `transformers` (max error < 2e-3 on logits of order 10); greedy output is token-for-token identical; cached decoding equals full recomputation; a left-padded batch equals each prompt run alone |
| **Decode is memory-bound** | batch 1 runs at 6.2 ms/step vs a 4.7 ms floor for reading the weights once at the measured 213 GB/s (75% of the floor). Batching 8 sequences costs only 16% more time for **7× the throughput** |
| **A one-line GQA change doubled large-batch throughput** | expanding the 2 KV heads to 14 with `repeat_interleave` copied the whole cache every layer, every step. Folding query heads into groups instead: 164 → 67 ms per step at batch 256 (1,559 → 3,823 tokens/s), bit-identical output |
| **Faster than transformers on the same GPU** | prefill 7,206 vs 5,925 tokens/s (1,024-token prompt); decode 6.2 vs 6.6 ms (batch 1) and 13.5 vs 17.1 ms (batch 16) |
| **Static batching wastes half the machine** | on 32 real chat prompts, **54%** of decode slots went to requests that had already finished, and **48%** of reserved KV cache was never used. Components 4 and 5 exist to recover this |

### What the executor computes

The model never sees text, only token ids. Each layer refines one vector per token (896 numbers for this model):

```
x = embed[token_ids]                                       # [batch, tokens, 896]
for each of 24 layers:
    x = x + Attention(RMSNorm(x))    # mix information *between* tokens
    x = x + MLP(RMSNorm(x))          # transform each token on its own
logits = RMSNorm(x) @ embedᵀ          # a score for each of 151,936 possible next tokens
```

- **Attention** projects each token to a query, key and value. A token's output is a weighted average of all
  earlier tokens' values, weighted by how well its query matches their keys (softmax(q·kᵀ/√d)). Earlier tokens'
  keys and values never change, so they are computed once and **stored in the KV cache**. That's why generating
  token 500 only runs the model on 1 token, not 500.
- **RoPE** encodes position by rotating each query/key pair of dimensions by an angle proportional to the
  position. A dot product of two rotated vectors depends only on the *difference* of their angles, so attention
  sees relative distance for free.
- **Grouped-query attention (GQA):** 14 query heads share just 2 key/value heads (7 each). The KV cache stores
  only those 2, so it is 7× smaller: **12 KB per token** (24 layers × 2 (K, V) × 2 heads × 64 dims × 2 bytes),
  i.e. 384 MB for one 32k-token conversation.
- **RMSNorm** rescales each vector to unit root-mean-square (cheaper than LayerNorm: no mean subtraction).
  **SwiGLU MLP**: `down(silu(gate(x)) * up(x))`, a gated feed-forward layer 5.4× wider than the model.

Two phases use the same code. **Prefill** runs the whole prompt at once (a big matrix × matrix product: lots of
arithmetic per weight loaded). **Decode** runs one new token per sequence (matrix × vector: each weight is loaded
from memory and used once per sequence). That difference decides almost everything about performance.

### Correctness

[`tests/test_model.py`](tests/test_model.py), all against `transformers`' own Qwen2 implementation, in float32 on
the CPU so only summation-order noise remains:

- prefill logits match (max error < 2e-3, identical argmax) on a chat prompt, prose and code
- feeding tokens one at a time through the KV cache equals one full forward pass
- a left-padded batch of different-length prompts equals running each prompt alone
- greedy generation is token-for-token identical to `transformers.generate`
- bf16 on the Apple GPU is at least as close to float32 as `transformers`' own bf16 model

Deliberately breaking the code (dropping the Q/K/V bias, rotating RoPE the wrong way, not masking padding) makes
these tests fail. Two things that *looked* like bugs weren't:

- **Hugging Face's greedy decoding isn't plain greedy.** The model's `generation_config.json` sets
  `repetition_penalty=1.1`, and `transformers` applies it even with `do_sample=False`. With it set to 1.0, the outputs
  are identical. Pin every sampling parameter when comparing engines.
- **bf16 drifts most on the first token.** Our bf16 logits agree with float32 at cosine 0.98 on position 0 and
  above 0.99 elsewhere. `transformers`' own bf16 model scores the same 0.98 there: the first token carries
  unusually large activations, and bf16 keeps only ~3 significant digits.

### Performance (bf16, Apple M4 Pro GPU via MPS, AC power)

Hardware limits were **measured**, not taken from a spec sheet: a 1 GiB copy gives **213 GB/s** of memory
bandwidth, and a 4096² bf16 matmul gives **7.4 TFLOP/s**. From those, a decode step can't be faster than either:

- **memory floor** = (weights 988 MB + KV cache read) / 213 GB/s, about 4.7 ms. Every step reads every weight once.
- **compute floor** = 2 FLOPs × 494M parameters × batch / 7.4 TFLOP/s.

| batch | measured step | memory floor | compute floor | tokens/s | limited by |
|---|---|---|---|---|---|
| 1 | 6.2 ms | 4.7 ms | 0.1 ms | 162 | memory, plus ~1.5 ms of overhead |
| 8 | 7.2 ms | 4.9 ms | 1.1 ms | 1,113 | memory |
| 16 | 13.5 ms | 5.1 ms | 2.1 ms | 1,184 | a slower matmul kernel (see below) |
| 64 | 23.8 ms | 6.5 ms | 8.5 ms | 2,692 | compute |
| 256 | 67.0 ms | 12.2 ms | 34.1 ms | 3,823 | compute (51% of peak) |

- **Why batching is nearly free at first:** the weights have to be read from memory every step regardless, so
  doing the arithmetic for 8 sequences instead of 1 adds almost nothing until the arithmetic itself becomes the
  bottleneck, somewhere around batch 32–64 here. That is the core argument for continuous batching.
- **The ~1.5 ms gap at batch 1** is per-operation overhead. One decode step issues ~1,460 PyTorch operations
  (counted with the profiler; some are free reshapes), and each GPU kernel costs ~2 µs just to dispatch (measured).
  On NVIDIA GPUs engines remove this by capturing the whole step once and replaying it (CUDA graphs); MPS has no
  equivalent.
- **The batch 8 → 16 cliff is Apple's matmul library, not this code.** The output projection (896 → 151,936)
  takes 1.2 ms up to batch 9, then 4.9 ms from batch 12: the library switches to a different kernel at that size,
  and it's 4× slower for this wide shape. Engines on NVIDIA GPUs hit the same class of problem in cuBLAS and fix it
  by profiling and tuning per shape.
- **Prefill is compute-bound:** 7,442 tokens/s at 512 tokens, about 72% of the measured matmul peak once you count
  only the work prefill actually does (the 136M-parameter output layer runs for the last token only). Short prompts
  are overhead-bound (3,066 tokens/s at 32 tokens); long ones slow down as attention's cost grows with the square of
  the length (5,354 tokens/s at 4,096).

#### The GQA fix

Grouped-query attention means 7 query heads read the same KV head. The obvious implementation, also the one in
many tutorials, expands K and V to 14 heads with `repeat_interleave` so they line up with the queries. That's a
full copy of the KV cache, 7× expanded, on every layer of every step: at batch 256 with 512 tokens of context,
~11 GB copied per step, then read back. Reshaping the *queries* instead (each group of 7 heads becomes one KV head's
"sequence") computes exactly the same thing with no copy:

| batch | `repeat_interleave` | grouped queries | speed-up |
|---|---|---|---|
| 1 | 6.6 ms | 6.2 ms | 1.1× |
| 8 | 9.7 ms | 7.2 ms | 1.4× |
| 64 | 48.3 ms | 23.8 ms | 2.0× |
| 256 | 164.3 ms | 67.0 ms | 2.5× |

#### Static batching: why the next components exist

32 real chat prompts ("What is 17 × 23?" … "Summarise the plot of Romeo and Juliet"), generated together, up to
256 tokens each. Output lengths ranged from 3 to 256 tokens (5 hit the cap, so the waste below is a lower bound):

- **54% of decode slots wasted.** The batch keeps stepping until its longest answer finishes, so "2+2" sits in the
  batch for 256 steps after answering in 3. **Continuous batching** (component 5) admits a new request into a slot
  the moment one finishes.
- **48% of the reserved KV cache never used.** Each row reserves room for prompt + 256 tokens up front, because
  its length isn't known in advance. A **paged KV cache** (component 4) hands out memory in small blocks as
  sequences actually grow, so the same memory fits roughly twice the batch.

### Limitations

- Qwen2 architecture only (no sliding-window attention); bf16/fp32 only.
- The KV cache is contiguous and statically sized; batching is static. Both are deliberate baselines.
- No CUDA graphs / `torch.compile`; attention uses PyTorch's built-in SDPA (a hand-written kernel is a later component).
- Benchmarks are single runs on one machine; decode is measured at a fixed 512-token context.

## Run it

```bash
uv sync
uv run pytest                    # correctness vs transformers (~10 s; downloads the 1 GB model once)
uv run python bench/bench.py     # results/bench.json + results/bench.png (~1 min, needs an Apple GPU)
```

```python
import torch
from bpetok.tokenizer import Tokenizer
from nanoengine.model import Qwen2
from nanoengine.generate import generate
from nanoengine.weights import download

path = download("Qwen/Qwen2.5-0.5B-Instruct")
tok = Tokenizer.from_file(path / "tokenizer.json", path / "tokenizer_config.json")
model = Qwen2.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", device="mps", dtype=torch.bfloat16)
prompt = tok.apply_chat_template([{"role": "user", "content": "Write a haiku about GPUs."}],
                                 add_generation_prompt=True, tokenize=True)
out = generate(model, [prompt], max_new_tokens=64, eos_ids={151645, 151643})
print(tok.decode(out.tokens[0], skip_special_tokens=True))
```

## References

- Hugging Face `transformers` [Qwen2 implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen2) (the reference for every test)
- Su et al., [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864) · Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245) · Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) · Zhang & Sennrich, [RMSNorm](https://arxiv.org/abs/1910.07467)
- Williams et al., [Roofline: an insightful visual performance model](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)
- NVIDIA, [Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- [safetensors format](https://github.com/huggingface/safetensors#format)

## License

MIT

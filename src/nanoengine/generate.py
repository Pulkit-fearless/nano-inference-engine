"""Static batching with greedy decoding: the baseline that continuous batching (a later component) replaces.

All prompts are left-padded to the same length, prefilled together, then decoded in lock-step. The batch
runs until its *longest* request finishes: rows that already hit EOS keep occupying the batch, doing work
whose output is thrown away. `wasted_row_steps` counts that waste.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import Qwen2


@dataclass
class GenerationResult:
    tokens: list[list[int]]  # generated ids per prompt (EOS included if produced)
    prefill_s: float = 0.0
    decode_s: float = 0.0
    decode_steps: int = 0
    wasted_row_steps: int = 0  # decode-step slots spent on rows that had already finished
    step_times: list[float] = field(default_factory=list)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def generate(model: Qwen2, prompts: list[list[int]], max_new_tokens: int, eos_ids: set[int] | None = None,
             time_steps: bool = False) -> GenerationResult:
    import time

    eos_ids = eos_ids or set()
    dev = model.device
    B = len(prompts)
    longest = max(len(p) for p in prompts)
    pad = torch.tensor([longest - len(p) for p in prompts], device=dev)
    tokens = torch.zeros(B, longest, dtype=torch.long, device=dev)  # pad value is irrelevant: it's masked out
    for b, p in enumerate(prompts):
        tokens[b, longest - len(p):] = torch.tensor(p)
    cache = model.new_cache(B, longest + max_new_tokens)

    res = GenerationResult(tokens=[[] for _ in range(B)])
    _sync(dev)
    t = time.perf_counter()
    logits = model.forward(tokens, cache, pad, last_only=True)
    nxt = logits[:, -1].argmax(-1)
    nxt_list = nxt.tolist()  # copying to the CPU forces the GPU work to finish
    res.prefill_s = time.perf_counter() - t

    done = [False] * B
    for step in range(max_new_tokens):
        for b in range(B):
            if not done[b]:
                res.tokens[b].append(nxt_list[b])
                done[b] = nxt_list[b] in eos_ids
        if all(done) or step == max_new_tokens - 1:
            break
        res.wasted_row_steps += sum(done)
        t = time.perf_counter()
        logits = model.forward(nxt[:, None], cache, pad, last_only=True)
        nxt = logits[:, -1].argmax(-1)
        nxt_list = nxt.tolist()
        dt = time.perf_counter() - t
        res.decode_s += dt
        res.decode_steps += 1
        if time_steps:
            res.step_times.append(dt)
    return res

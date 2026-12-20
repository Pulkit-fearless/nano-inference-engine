"""Qwen2 forward pass, written as plain tensor operations.

One decoder layer (x24):
    h = x + Attention(RMSNorm(x))        attention: fused QKV projection -> RoPE -> causal GQA -> output projection
    x = h + MLP(RMSNorm(h))              MLP: SwiGLU, down(silu(gate(x)) * up(x))
then a final RMSNorm and the output projection (tied to the token embedding matrix for this model).

Numerics deliberately mirror Hugging Face transformers' Qwen2 (RMSNorm in fp32, RoPE tables in fp32 cast to the
model dtype), so logits can be compared with the reference to fp32 rounding error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .weights import download, load_safetensors


@dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_file(cls, path: Path) -> Config:
        raw = json.loads(Path(path).read_text())
        if raw.get("model_type") != "qwen2" or raw.get("use_sliding_window"):
            raise NotImplementedError("only Qwen2 without sliding-window attention is supported")
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__})

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        """KV-cache memory one token costs: K and V, for every layer and KV head."""
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * dtype.itemsize


class KVCache:
    """Contiguous KV cache: one fixed-size slab per sequence, [layers, batch, kv_heads, max_len, head_dim].

    Simple, and wasteful: every sequence reserves max_len slots up front whether it uses them or not.
    The paged KV cache (a later component) replaces this.
    """

    def __init__(self, cfg: Config, batch: int, max_len: int, device, dtype):
        shape = (cfg.num_hidden_layers, batch, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0  # slots filled so far (the same for every row; left padding absorbs length differences)

    @property
    def max_len(self) -> int:
        return self.k.shape[3]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Normalise by the root-mean-square (no mean subtraction, unlike LayerNorm), in fp32 for stability.
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Qwen2:
    def __init__(self, cfg: Config, weights: dict[str, torch.Tensor], device="cpu", dtype=torch.bfloat16):
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype

        def w(name):
            return weights[name].to(device=self.device, dtype=dtype)

        self.embed = w("model.embed_tokens.weight")
        self.lm_head = self.embed if cfg.tie_word_embeddings else w("lm_head.weight")
        self.norm = w("model.norm.weight")
        self.layers = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            self.layers.append({
                "ln1": w(p + "input_layernorm.weight"),
                "ln2": w(p + "post_attention_layernorm.weight"),
                # One [q;k;v] matmul instead of three, and one [gate;up] instead of two: fewer, larger kernels.
                "qkv_w": torch.cat([w(a + "q_proj.weight"), w(a + "k_proj.weight"), w(a + "v_proj.weight")]),
                "qkv_b": torch.cat([w(a + "q_proj.bias"), w(a + "k_proj.bias"), w(a + "v_proj.bias")]),
                "o_w": w(a + "o_proj.weight"),
                "gate_up_w": torch.cat([w(m + "gate_proj.weight"), w(m + "up_proj.weight")]),
                "down_w": w(m + "down_proj.weight"),
            })
        # RoPE: dimension pair i rotates by angle pos * theta^(-2i/d). Low i spin fast (local order),
        # high i spin slowly (long-range position). Precomputed once for every position.
        d = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))
        angles = torch.outer(torch.arange(cfg.max_position_embeddings, dtype=torch.float32), inv_freq)
        emb = torch.cat((angles, angles), dim=-1)
        self.cos = emb.cos().to(self.device)
        self.sin = emb.sin().to(self.device)

    @classmethod
    def from_pretrained(cls, repo: str, device="cpu", dtype=torch.bfloat16) -> Qwen2:
        d = download(repo)
        return cls(Config.from_file(d / "config.json"), load_safetensors(d / "model.safetensors"), device, dtype)

    def new_cache(self, batch: int, max_len: int) -> KVCache:
        return KVCache(self.cfg, batch, max_len, self.device, self.dtype)

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, cache: KVCache, pad: torch.Tensor | None = None,
                last_only: bool = False) -> torch.Tensor:
        """Run T new tokens per row through the model, appending their K/V to the cache.

        tokens: [B, T] ids. Prefill passes the whole (left-padded) prompt; each decode step passes T=1.
        pad:    [B] number of left-padding tokens per row (0 if all rows are the same length).
        Returns logits [B, T, vocab], or [B, 1, vocab] with last_only (all that generation needs).
        """
        cfg = self.cfg
        B, T = tokens.shape
        s0 = cache.length
        if s0 + T > cache.max_len:
            raise ValueError("KV cache is full")
        pad = torch.zeros(B, dtype=torch.long, device=self.device) if pad is None else pad.to(self.device)
        slots = torch.arange(s0, s0 + T, device=self.device)
        # Rotary position = cache slot minus this row's left padding, so real tokens start at position 0.
        positions = (slots[None, :] - pad[:, None]).clamp(min=0)  # [B, T]
        cos = self.cos[positions].to(self.dtype)[:, None]  # [B, 1, T, d]: broadcast over heads
        sin = self.sin[positions].to(self.dtype)[:, None]

        # Which cached keys each new query may attend to: causal (key slot <= query slot) and not padding.
        # A padding query attends only to itself, so its (unused) row is never all-masked (which gives NaN).
        key_slots = torch.arange(s0 + T, device=self.device)
        causal = key_slots[None, :] <= slots[:, None]  # [T, S]
        real_key = key_slots[None, :] >= pad[:, None]  # [B, S]
        is_self = key_slots[None, :] == slots[:, None]  # [T, S]
        mask = (causal[None] & real_key[:, None]) | is_self[None]  # [B, T, S]
        mask = mask[:, None]  # [B, 1, T, S]

        n_q, n_kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        group = n_q // n_kv
        group_mask = mask[:, :, None].expand(B, 1, group, T, s0 + T).reshape(B, 1, group * T, s0 + T)
        x = self.embed[tokens]  # [B, T, hidden]
        for i, L in enumerate(self.layers):
            h = rms_norm(x, L["ln1"], cfg.rms_norm_eps)
            qkv = F.linear(h, L["qkv_w"], L["qkv_b"])
            q, k, v = qkv.split([n_q * d, n_kv * d, n_kv * d], dim=-1)
            q = q.view(B, T, n_q, d).transpose(1, 2)  # [B, heads, T, d]
            k = k.view(B, T, n_kv, d).transpose(1, 2)
            v = v.view(B, T, n_kv, d).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin

            cache.k[i, :, :, s0:s0 + T] = k
            cache.v[i, :, :, s0:s0 + T] = v
            keys, values = cache.k[i, :, :, :s0 + T], cache.v[i, :, :, :s0 + T]
            # Grouped-query attention: 14 query heads share 2 KV heads (7 each), which is why the cache is 7x
            # smaller than full multi-head attention. Query head h uses KV head h // 7, so fold each group of 7
            # query heads into the sequence axis and attend to its KV head directly. (Expanding K/V to 14 heads
            # with repeat_interleave gives identical results but copies the whole cache every layer, every step.)
            qg = q.reshape(B, n_kv, group * T, d)
            attn = F.scaled_dot_product_attention(qg, keys, values, attn_mask=group_mask)  # softmax(qk^T/sqrt(d)) v
            attn = attn.view(B, n_q, T, d)
            x = x + F.linear(attn.transpose(1, 2).reshape(B, T, n_q * d), L["o_w"])

            h = rms_norm(x, L["ln2"], cfg.rms_norm_eps)
            gate, up = F.linear(h, L["gate_up_w"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, L["down_w"])

        cache.length = s0 + T
        if last_only:
            x = x[:, -1:]
        return F.linear(rms_norm(x, self.norm, cfg.rms_norm_eps), self.lm_head)

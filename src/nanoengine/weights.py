"""Download a model from the Hugging Face Hub and read its weights.

safetensors is a deliberately simple format:
    [8 bytes: little-endian u64 header length N][N bytes: JSON header][raw tensor bytes]
The header maps each tensor name to {"dtype", "shape", "data_offsets": [start, end]} within the byte
section. Unlike pickle-based .bin checkpoints there is no code to execute, and tensors can be memory-mapped.
"""

from __future__ import annotations

import json
import mmap
import struct
import urllib.request
from pathlib import Path

import torch

CACHE_DIR = Path.home() / ".cache" / "nanoengine"
FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def download(repo: str, revision: str = "main") -> Path:
    """Fetch the files a Qwen2-style model needs into a local directory (also loadable by transformers)."""
    d = CACHE_DIR / repo.replace("/", "--") / revision
    d.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (d / name).exists():
            continue
        part = d / f"{name}.part"
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{name}") as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        part.rename(d / name)
    return d


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Read every tensor in a .safetensors file into CPU memory."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    base = 8 + n
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = data[base + start: base + end]  # copies out of the mapping
        t = torch.frombuffer(bytearray(raw), dtype=DTYPES[info["dtype"]]) if raw else torch.empty(0, dtype=DTYPES[info["dtype"]])
        tensors[name] = t.reshape(info["shape"])
    data.close()
    return tensors

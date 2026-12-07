"""int8 dynamic quantization, compact fp16 export and CPU speed benchmark."""
from __future__ import annotations

import platform
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn


def _pick_engine():
    engines = torch.backends.quantized.supported_engines
    arm = platform.machine().lower().startswith(("arm", "aarch"))
    for name in (("qnnpack", "fbgemm") if arm else ("fbgemm", "x86", "qnnpack")):
        if name in engines:
            torch.backends.quantized.engine = name
            return name
    return torch.backends.quantized.engine


def quantize_int8(model: nn.Module) -> nn.Module:
    """Linear layers -> int8 weights (activations quantized on the fly). ~4x smaller, faster on CPU."""
    _pick_engine()
    model = model.float().eval()
    with warnings.catch_warnings():
        # torch.ao eager quantization is deprecated in favour of torchao, but
        # it still works on stock PyTorch, including ARM builds for the Pi.
        warnings.simplefilter("ignore")
        q = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    return q


def export_fp16(checkpoint: str | Path, out: str | Path) -> dict:
    """Drop optimizer state and store weights as fp16 (half the download size)."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    keep = {k: ck[k] for k in ("version", "config", "tokenizer", "step", "mode", "best_val", "tokens_seen", "approved") if k in ck}
    keep["model"] = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    torch.save(keep, out)
    return {"in_mb": round(Path(checkpoint).stat().st_size / 2**20, 2), "out_mb": round(Path(out).stat().st_size / 2**20, 2)}


@torch.no_grad()
def benchmark(model, tok, prompt: str = "안녕! 오늘 뭐 하고 놀까?", new_tokens: int = 64, threads: int = 0) -> dict:
    from .chat_format import encode_dialogue
    from .generate import generate

    if threads:
        torch.set_num_threads(threads)
    toks, _ = encode_dialogue(tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
    generate(model, toks, set(), max_new_tokens=4, temperature=0)  # warmup
    t0 = time.perf_counter()
    first = generate(model, toks, set(), max_new_tokens=1, temperature=0)
    t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = generate(model, toks, set(), max_new_tokens=new_tokens, temperature=0)
    dt = time.perf_counter() - t0
    return {"prompt_tokens": len(toks), "first_token_s": round(t_first, 4), "new_tokens": len(out),
            "tokens_per_s": round(len(out) / dt, 2), "threads": torch.get_num_threads(),
            "engine": torch.backends.quantized.engine, "machine": platform.machine(), "_": len(first)}

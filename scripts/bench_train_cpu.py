#!/usr/bin/env python3
"""Measure pretraining step time on this CPU for the pi-ml model (random tokens).

Same model shape, batch and block as the Actions sessions (preset "pi", 32k vocab,
batch 8 x 512). Variants are timed one by one in fresh processes, so one variant's
thread pools or compiled graphs do not leak into the next:

  fp32            the current FP32 path (AdamW foreach)
  fp32_fused      AdamW(fused=True): one kernel per parameter group, same update rule
  fp32_compile    torch.compile of the model (inductor, CPU)
  bf16            the current bf16 autocast path (only meaningful with native bf16)

Each variant also reports the loss after its steps from identical initial weights
and batches, so a speed-up that changes the numbers shows up next to it.

    python scripts/bench_train_cpu.py --steps 12 --out reports/v12/bench_train_cpu.json
    ATEN_CPU_CAPABILITY=avx2 python scripts/bench_train_cpu.py ...   # AVX2-only host
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

VARIANTS = ("fp32", "fp32_fused", "fp32_compile", "bf16")


def one(variant: str, steps: int, warm: int, threads: int) -> dict:
    import contextlib

    import torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from hgai11.model import HGAILM, make_config
    from hgai11.train import cpu_has_native_bf16

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = HGAILM(make_config("pi", 32000, dropout=0.0))
    model.train()
    opt = model.optimizer(3e-4, 0.1)
    if variant == "fp32_fused":
        groups = [{"params": g["params"], "weight_decay": g["weight_decay"]} for g in opt.param_groups]
        opt = torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.95), fused=True)
    fwd = torch.compile(model) if variant == "fp32_compile" else model
    ctx = torch.autocast("cpu", dtype=torch.bfloat16) if variant == "bf16" else contextlib.nullcontext()
    g = torch.Generator().manual_seed(1)
    batches = [torch.randint(0, 32000, (8, 513), generator=g) for _ in range(warm + steps)]
    times, loss = [], None
    for i, b in enumerate(batches):
        t = time.perf_counter()
        with ctx:
            _, l = fwd(b[:, :-1], b[:, 1:])
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss = float(l.detach())
        if i >= warm:
            times.append(time.perf_counter() - t)
    times.sort()
    med = times[len(times) // 2]
    return {"variant": variant, "median_s_per_step": round(med, 4), "steps_per_min": round(60 / med, 2),
            "final_loss": round(loss, 5), "threads": threads, "torch": torch.__version__,
            "cpu_capability": torch.backends.cpu.get_cpu_capability(), "native_bf16": cpu_has_native_bf16()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.one:
        print(json.dumps(one(a.one, a.steps, a.warm, a.threads)))
        return 0
    rows = []
    for v in a.variants.split(","):
        r = subprocess.run([sys.executable, __file__, "--one", v, "--steps", str(a.steps), "--warm", str(a.warm),
                            "--threads", str(a.threads)], capture_output=True, text=True)
        if r.returncode:
            rows.append({"variant": v, "error": r.stderr.strip().splitlines()[-1:]})
        else:
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(json.dumps(rows[-1]), file=sys.stderr)
    base = next((r for r in rows if r.get("variant") == "fp32" and "median_s_per_step" in r), None)
    for r in rows:
        if base and "median_s_per_step" in r:
            r["speedup_vs_fp32"] = round(base["median_s_per_step"] / r["median_s_per_step"], 3)
    out = {"aten_cpu_capability_env": os.environ.get("ATEN_CPU_CAPABILITY"), "rows": rows}
    if a.out:
        prev = []
        if os.path.exists(a.out):
            prev = json.load(open(a.out))
            prev = prev if isinstance(prev, list) else [prev]
        json.dump(prev + [out], open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

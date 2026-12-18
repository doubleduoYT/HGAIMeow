#!/usr/bin/env python3
"""Record what an Actions runner offers for CPU training, and pick a thread count.

Prints (and writes as JSON) the CPU model, vCPUs, threads per core, hypervisor,
kernel, the CPU flags that decide training speed, torch's own CPU capability and
whether bf16 autocast will be used (the same rule as hgai11.train: native
AMX-BF16 or AVX512-BF16 only).

With --pick-threads it times a few real training steps (scripts/bench_train_cpu.py,
FP32 or bf16 exactly as training will run) at each candidate thread count and
prints the fastest. Candidates: the vCPU count, and the physical core count when
the host exposes SMT siblings. Thread count changes speed only, not the update rule.

    python scripts/runner_probe.py --out work/reports/runner_probe.json --pick-threads
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys

FLAGS = ("avx2", "fma", "avx512f", "avx512bw", "avx512_vnni", "avx512_bf16", "avx_vnni",
         "amx_tile", "amx_bf16", "amx_int8")


def lscpu() -> dict:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    except OSError:
        return {}
    d = {}
    for ln in out.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def cpu_flags() -> set:
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("flags"):
                return set(ln.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def probe() -> dict:
    l, f = lscpu(), cpu_flags()
    rec = {
        "cpu_model": l.get("Model name"), "vcpus": int(l.get("CPU(s)", os.cpu_count() or 0)),
        "threads_per_core": int(l.get("Thread(s) per core", 1) or 1),
        "cores_per_socket": l.get("Core(s) per socket"), "hypervisor": l.get("Hypervisor vendor"),
        "l3": l.get("L3 cache"), "kernel": platform.release(),
        "flags": {k: (k in f) for k in FLAGS},
    }
    rec["native_bf16"] = rec["flags"]["amx_bf16"] or rec["flags"]["avx512_bf16"]
    try:
        import torch
        rec["torch"] = torch.__version__
        rec["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception as e:  # torch is optional for the record itself
        rec["torch"] = f"unavailable: {e.__class__.__name__}"
    return rec


def pick_threads(rec: dict, steps: int) -> dict:
    v = rec["vcpus"]
    cands = sorted({v, max(1, v // rec["threads_per_core"])}, reverse=True)
    variant = "bf16" if rec["native_bf16"] else "fp32"
    if len(cands) == 1:
        return {"threads": v, "variant": variant, "timed": False, "reason": "no SMT siblings: one candidate"}
    here = os.path.dirname(os.path.abspath(__file__))
    res = {}
    for t in cands:
        r = subprocess.run([sys.executable, os.path.join(here, "bench_train_cpu.py"), "--one", variant,
                            "--steps", str(steps), "--warm", "1", "--threads", str(t)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            res[t] = json.loads(r.stdout.strip().splitlines()[-1])["steps_per_min"]
    if not res:
        return {"threads": v, "variant": variant, "timed": False, "reason": "benchmark failed"}
    best = max(res, key=res.get)
    # keep the vCPU count unless the alternative is clearly (>5%) faster
    if best != v and v in res and res[best] < res[v] * 1.05:
        best = v
    return {"threads": best, "variant": variant, "timed": True, "steps_per_min_by_threads": res}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--pick-threads", action="store_true")
    ap.add_argument("--bench-steps", type=int, default=3)
    a = ap.parse_args()
    rec = probe()
    if a.pick_threads:
        rec["thread_choice"] = pick_threads(rec, a.bench_steps)
    # plain lines for log scrapers (scripts/runner_telemetry.py)
    print(f"Model name: {rec['cpu_model']}")
    print(f"cpu_flags: {' '.join(k for k, v in rec['flags'].items() if v)}")
    print(f"torch_version: {rec.get('torch')}")
    print(f"torch_cpu_capability: {rec.get('torch_cpu_capability')}")
    print("native bf16: " + ("yes, bf16 autocast" if rec["native_bf16"] else "no, fp32 training"))
    print(json.dumps(rec, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

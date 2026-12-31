"""Training throughput of the 105M model on this machine: tokens/s of a full step (forward, backward,
AdamW update) for each (precision, threads, micro-batch) setting, block 512.

It trains a throwaway copy on random tokens: no checkpoint is read or written, so it can run next to the
real pretraining. Speed does not depend on the token values.

    python -m hgai12.bench_pretrain --amp fp32,bf16 --threads 2,4 --micro 2,4,8 --steps 3 --out bench.json
    python -m hgai12.bench_pretrain --device cuda --amp auto --micro 8,16,32 --steps 10   (a GPU)
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext

import torch

from hgai12.archcalc import CANDIDATES, NEXTGEN, V11_PI
from hgai12.model import Config12, HGAI12LM
from hgai12.pretrain import machine_info


def peak_rss_mb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None


def one(arch, dev, amp, threads, micro, block, steps, warmup):
    if dev.type == "cpu":
        torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = HGAI12LM(Config12(**{**arch.model_kwargs(), "block_size": block})).to(dev)
    opt = model.optimizer(1e-4)
    scaler = None
    if amp == "fp32":
        ctx = nullcontext()
    elif dev.type == "cuda":
        half = torch.bfloat16 if (amp == "bf16" or (amp == "auto" and torch.cuda.is_bf16_supported())) else torch.float16
        ctx = torch.autocast("cuda", dtype=half)
        scaler = torch.amp.GradScaler("cuda") if half == torch.float16 else None
        amp = "bf16" if half == torch.bfloat16 else "fp16"
    else:
        ctx = torch.autocast("cpu", dtype=torch.bfloat16)
    times = []
    try:
        for i in range(warmup + steps):
            x = torch.randint(5, 32000, (micro, block), device=dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.monotonic()
            with ctx:
                _, loss = model(x, x)
            (scaler.scale(loss) if scaler else loss).backward()
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(time.monotonic() - t)
    except RuntimeError as e:   # out of memory on a GPU
        return {"amp": amp, "threads": threads, "micro": micro, "error": str(e)[:200]}
    s = sum(times) / len(times)
    r = {"amp": amp, "threads": threads if dev.type == "cpu" else None, "micro": micro, "s_per_step": round(s, 3),
         "tokens_per_s": round(micro * block / s, 1), "peak_rss_mb": round(peak_rss_mb() or 0)}
    if dev.type == "cuda":
        r["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        torch.cuda.reset_peak_memory_stats()
    del model, opt
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="E-gqa7-896x10")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", default="fp32,bf16")
    ap.add_argument("--threads", default="2,4")
    ap.add_argument("--micro", default="2,4,8")
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    arch = {x.name: x for x in CANDIDATES + [V11_PI] + NEXTGEN}[a.arch]
    dev = torch.device("cuda" if a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    info = {**machine_info(dev), "torch": torch.__version__, "default_threads": torch.get_num_threads(),
            "device": str(dev), "block": a.block, "arch": a.arch}
    print(json.dumps(info), flush=True)
    rows = []
    threads = [int(t) for t in a.threads.split(",")] if dev.type == "cpu" else [0]
    for amp in a.amp.split(","):
        if dev.type == "cpu" and amp == "bf16" and not info["native_bf16"]:
            rows.append({"amp": amp, "skipped": "no native bf16 on this CPU (emulated bf16 is slower than fp32)"})
            print(json.dumps(rows[-1]), flush=True)
            continue
        for th in threads:
            for m in [int(x) for x in a.micro.split(",")]:
                rows.append(one(arch, dev, amp, th, m, a.block, a.steps, a.warmup))
                print(json.dumps(rows[-1]), flush=True)
    ok = [r for r in rows if "tokens_per_s" in r]
    best = max(ok, key=lambda r: r["tokens_per_s"]) if ok else None
    res = {"machine": info, "rows": rows, "best": best}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps({"best": best}), flush=True)
    return res


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Append one pretraining session's runner record to a JSONL file (carried across sessions).

Combines the runner probe (CPU model, flags, bf16, threads) with what the session did:
start/end step, wall minutes, steps per minute, validation loss at the end and the
best validation loss carried by the checkpoint.

    python scripts/session_record.py --session 3 --run 123 --start-step 70900 --start-time 1734500000 \
        --probe work/reports/runner_probe_3.json --checkpoint work/checkpoints/hgai11_pretrain.last.pt \
        --out work/reports/runner_sessions.jsonl
"""
from __future__ import annotations

import argparse
import json
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--start-step", type=int, required=True)
    ap.add_argument("--start-time", type=float, required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--log", default="work/reports/pretrain_log.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    c = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    probe = json.load(open(a.probe))
    end = int(c["step"])
    minutes = (time.time() - a.start_time) / 60
    last_val = None
    try:
        for ln in open(a.log, encoding="utf-8"):
            r = json.loads(ln)
            if a.start_step < int(r.get("step", 0)) <= end:
                last_val = r.get("val_loss")
    except OSError:
        pass
    rec = {
        "session": a.session, "run": a.run, "cpu_model": probe.get("cpu_model"), "vcpus": probe.get("vcpus"),
        "threads_per_core": probe.get("threads_per_core"), "hypervisor": probe.get("hypervisor"),
        "kernel": probe.get("kernel"), "flags": probe.get("flags"), "native_bf16": probe.get("native_bf16"),
        "torch_cpu_capability": probe.get("torch_cpu_capability"),
        "threads": (probe.get("thread_choice") or {}).get("threads"),
        "start_step": a.start_step, "end_step": end, "steps": end - a.start_step,
        "wall_minutes": round(minutes, 1),
        "steps_per_min": round((end - a.start_step) / minutes, 2) if minutes > 0 else None,
        "val_loss_end": last_val, "best_val": c.get("best_val"), "target": c.get("total_steps"),
    }
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

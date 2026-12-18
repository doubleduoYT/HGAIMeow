#!/usr/bin/env python3
"""Per-runner training telemetry from GitHub Actions job logs (read-only).

For every job of the given runs that trained (pretraining sessions, SFT/evaluate
jobs) it records: CPU model, the CPU flags that matter for training speed (when
the log has them), whether bf16 autocast was on, the step range, wall minutes,
steps per minute and the validation-loss trend. Nothing is started or changed.

    python scripts/runner_telemetry.py 49825746619 50157104882 --out reports/v12/runner_telemetry.json

Needs the gh CLI (job logs: GET repos/{repo}/actions/jobs/{id}/logs).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

REPO = "doubleduoyt/hgaimeow"
# flags printed by the session workflows (rev 2+) or found in a full /proc/cpuinfo dump
SPEED_FLAGS = ("avx2", "fma", "avx512f", "avx512bw", "avx512_vnni", "avx512_bf16", "avx_vnni",
               "amx_tile", "amx_bf16", "amx_int8")
TS = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r'\{"step": (\d+), "train_loss": ([\d.na]+), "val_loss": ([\d.na]+), "best_val": ([\d.]+), '
                  r'"lr": ([\d.e-]+), "tokens_seen": (\d+), "minutes": ([\d.]+)')


def gh(path: str) -> str:
    return subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout


def parse_log(text: str) -> dict:
    lines = [ANSI.sub("", TS.sub("", ln)) for ln in text.splitlines()]
    body = [ln for ln in lines if not ln.lstrip().startswith(("lscpu", "grep", "python", "echo"))]
    rec: dict = {"cpu_model": None, "vcpus": None, "flags": {}, "bf16_autocast": None, "native_bf16_probe": None,
                 "torch": None}
    for ln in body:
        m = re.match(r"\s*Model name:\s+(.*)", ln)
        if m and not rec["cpu_model"]:
            rec["cpu_model"] = m.group(1).strip()
        m = re.match(r"\s*CPU\(s\):\s+(\d+)", ln)
        if m and not rec["vcpus"]:
            rec["vcpus"] = int(m.group(1))
        m = re.match(r"\s*cpu_flags:\s*(.*)", ln)        # rev 2 workflows print the relevant subset
        if m:
            have = set(m.group(1).split())
            rec["flags"] = {f: f in have for f in SPEED_FLAGS}
        m = re.match(r"\s*torch_version:\s*(\S+)", ln)
        if m:
            rec["torch"] = m.group(1)
        s = ln.strip()
        if s in ("amx_bf16", "avx512_bf16"):
            rec["native_bf16_probe"] = s
        elif s == "no native bf16: fp32 training":
            rec["native_bf16_probe"] = "none"
        if "cpu autocast bf16 on" in ln:
            rec["bf16_autocast"] = True
    if rec["bf16_autocast"] is None and rec["native_bf16_probe"] is not None:
        rec["bf16_autocast"] = rec["native_bf16_probe"] != "none"
    steps = []
    for ln in body:
        m = STEP.search(ln)
        if m:
            steps.append({"step": int(m.group(1)), "val": float(m.group(3)) if m.group(3) != "nan" else None,
                          "best": float(m.group(4)), "minutes": float(m.group(7))})
    m = next((re.search(r"resume from \S+ step=(\d+)", ln) for ln in body if "resume from" in ln), None)
    start = int(m.group(1)) if m else (steps[0]["step"] if steps else None)
    if steps:
        end, minutes = steps[-1]["step"], steps[-1]["minutes"]
        rec.update(start_step=start, end_step=end, train_minutes=minutes,
                   steps_per_min=round((end - start) / minutes, 2) if minutes else None,
                   val_first=steps[0]["val"], val_last=steps[-1]["val"],
                   val_min=min(s["val"] for s in steps if s["val"] is not None), best_val_carried=steps[-1]["best"])
    rec["time_budget_hit"] = any("time budget reached" in ln for ln in body)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        jobs = json.loads(gh(f"repos/{REPO}/actions/runs/{run}/jobs?per_page=100"))["jobs"]
        for j in jobs:
            if not re.search(r"session|evaluate|sft|pretrain|train", j["name"]) or j["status"] != "completed":
                continue
            try:
                rec = parse_log(gh(f"repos/{REPO}/actions/jobs/{j['id']}/logs"))
            except subprocess.CalledProcessError:
                continue
            if not rec["cpu_model"]:
                continue
            rec.update(run=int(run), job=j["id"], name=j["name"], conclusion=j["conclusion"])
            rows.append(rec)
            print(f"{run} {j['name'][:22]:22} {rec['cpu_model'][:38]:38} bf16={rec['bf16_autocast']!s:5} "
                  f"steps={rec.get('start_step')}->{rec.get('end_step')} spm={rec.get('steps_per_min')}",
                  file=sys.stderr)
    by_cpu: dict = {}
    for r in rows:
        if r.get("steps_per_min") is None or "session" not in r["name"]:
            continue
        k = f"{r['cpu_model']} | bf16={r['bf16_autocast']}"
        by_cpu.setdefault(k, []).append(r["steps_per_min"])
    summary = {k: {"sessions": len(v), "steps_per_min_mean": round(sum(v) / len(v), 2),
                   "min": min(v), "max": max(v)} for k, v in sorted(by_cpu.items())}
    out = {"runs": [int(r) for r in a.runs], "jobs": rows, "by_cpu": summary}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

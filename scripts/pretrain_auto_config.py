#!/usr/bin/env python3
"""Validate PRETRAIN_AUTO.json and print GitHub Actions outputs (key=value lines).

Fields:
  mode               "pretrain+sft" (continue to target_step, then SFT + evaluation),
                     "pretrain-only", or "sft-only" (SFT + evaluation of an existing checkpoint)
  source_run_id      run holding the checkpoint to continue from
  source_artifact    exact artifact name, or "latest:<prefix>" (newest <prefix>-<n> of that run)
  data_run_id        run holding ml-training-data (tokenizer + packed data); must match the checkpoint
  sft_data_run_id    run holding ml-sft-data (0: use the SFT sets of the data artifact)
  target_step        pretraining step to reach (exactly; sessions continue until then)
  lr, warmup         peak LR and warmup for a NEW LR segment (an unfinished plan keeps its own)
  max_sessions       optional cap below the workflow's session count
  sft_init           "last" (the target-step checkpoint) or "best" (lowest validation loss)
  sft_steps, sft_lr, sft_eval_batches, sft_variants
  evaluation         "sft-eval" (one SFT per variant + answer-level evaluation, pi_ml_sft_eval.yml) or
                     "ablation" (the A/B/C/D SFT ablation of sft_ablation_v12.yml with ablation_config;
                     that config must ask for sft_init "last" and require_step >= target_step)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys


def outputs(c: dict, max_sessions: int, base_dir: str | None = None) -> dict:
    mode = c["mode"]
    if mode not in ("pretrain+sft", "pretrain-only", "sft-only"):
        raise ValueError(f"mode {mode!r}")
    target = int(c["target_step"])
    if not 0 < target <= 1_000_000:
        raise ValueError(f"target_step {target}")
    src = str(c["source_artifact"])
    if not src or any(ch in src for ch in " \"'$`;|&"):
        raise ValueError(f"source_artifact {src!r}")
    init = c.get("sft_init", "last")
    if init not in ("last", "best"):
        raise ValueError(f"sft_init {init!r}")
    variants = c.get("sft_variants", ["default"])
    if not variants or not all(v in ("default", "control") for v in variants):
        raise ValueError(f"sft_variants {variants!r}")
    ms = int(c.get("max_sessions", max_sessions))
    if not 1 <= ms <= max_sessions:
        raise ValueError(f"max_sessions {ms} (workflow has {max_sessions})")
    evaluation = c.get("evaluation", "sft-eval")
    if evaluation not in ("sft-eval", "ablation"):
        raise ValueError(f"evaluation {evaluation!r}")
    abl = str(c.get("ablation_config", ""))
    if evaluation == "ablation":
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.json", abl):
            raise ValueError(f"ablation_config {abl!r}")
        if base_dir is not None:
            ac = json.load(open(os.path.join(base_dir, abl)))
            if ac.get("sft_init") != init or int(ac.get("require_step", 0)) < target:
                raise ValueError(f"{abl}: sft_init must be {init!r} and require_step >= {target}")
    lr = float(c.get("lr", 3e-4))
    if not 0 < lr < 1e-2:
        raise ValueError(f"lr {lr}")
    return {
        "pretrain": "true" if mode != "sft-only" else "false",
        "evaluate": "true" if mode != "pretrain-only" and evaluation == "sft-eval" else "false",
        "ablation": "true" if mode != "pretrain-only" and evaluation == "ablation" else "false",
        "ablation_config": abl,
        "max_sessions": str(ms),
        "data_run": str(int(c["data_run_id"])),
        "sft_data_run": str(int(c.get("sft_data_run_id", 0))),
        "source_run": str(int(c["source_run_id"])),
        "source_artifact": src,
        "target_step": str(target),
        "lr": str(lr),
        "warmup": str(int(c.get("warmup", 500))),
        "sft_init": init,
        "sft_steps": str(int(c.get("sft_steps", 5000))),
        "sft_lr": str(float(c.get("sft_lr", 2e-4))),
        "sft_eval_batches": str(int(c.get("sft_eval_batches", 32))),
        "variants": json.dumps(variants),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--max-sessions", type=int, required=True)
    a = ap.parse_args()
    for k, v in outputs(json.load(open(a.config)), a.max_sessions, os.path.dirname(os.path.abspath(a.config))).items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Small-scale pilot pretraining for Track B architecture selection.

Every candidate sees the same token stream (same seed, batch and steps) from the
same packed V12 corpus and is scored on the same held-out batches, so the
validation losses are comparable. A pilot of a few million tokens ranks
architectures roughly; it is not a trained model and is never deployed.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from hgai11.train import TokenBinData, cpu_amp_enabled
from hgai12.archcalc import CANDIDATES, NEXTGEN, V11_PI
from hgai12.model import Config12, HGAI12LM


def lr_at(step, lr, warmup, total, min_ratio=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def val_loss(model, data, batches, bs, ctx, seed=1234, device=None, groups=1):
    """Mean loss over `batches` draws of bs * groups windows; groups > 1 evaluates one draw in pieces of bs
    (same windows, same mean, less memory)."""
    model.eval()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(batches):
        x, y = data.batch("val", bs * groups, rng)
        if device is not None:
            x, y = x.to(device), y.to(device)
        with ctx:
            out.append(float(np.mean([float(model(x[i * bs:(i + 1) * bs], y[i * bs:(i + 1) * bs])[1])
                                      for i in range(groups)])))
    model.train()
    return float(np.mean(out))


@torch.no_grad()
def full_val_loss(model, val, block, ctx, bs=4):
    """Mean next-token loss over the whole held-out split, in consecutive windows (deterministic)."""
    model.eval()
    n = (len(val) - 1) // block
    tot, cnt = 0.0, 0
    for i in range(0, n, bs):
        starts = range(i * block, min(n, i + bs) * block, block)
        x = torch.from_numpy(np.stack([val[s:s + block] for s in starts]).astype(np.int64))
        y = torch.from_numpy(np.stack([val[s + 1:s + 1 + block] for s in starts]).astype(np.int64))
        with ctx:
            loss = float(model(x, y)[1])
        tot += loss * x.numel()
        cnt += x.numel()
    model.train()
    return tot / max(1, cnt), cnt


def bpb(nats_per_token, bytes_per_token):
    """Bits per UTF-8 byte: comparable across tokenizers on the same text."""
    return round(nats_per_token / math.log(2) / bytes_per_token, 4) if bytes_per_token else None


def run(name, data_prefix, steps, batch, block, lr, warmup, eval_every, eval_batches, amp, log, max_minutes=0,
        vocab=None, val_bytes_per_token=None, full_val=False):
    arch = {a.name: a for a in CANDIDATES + [V11_PI] + NEXTGEN}[name]
    kw = {**arch.model_kwargs(), "block_size": block}
    if vocab:
        kw["vocab_size"] = vocab
    cfg = Config12(**kw)
    torch.manual_seed(0)
    model = HGAI12LM(cfg)
    opt = model.optimizer(lr)
    data = TokenBinData(data_prefix, block)
    rng = np.random.default_rng(0)
    use_bf16 = cpu_amp_enabled(amp)
    ctx = torch.autocast("cpu", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.monotonic()
    train_s = 0.0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, warmup, steps)
        t = time.monotonic()
        x, y = data.batch("train", batch, rng)
        with ctx:
            _, loss = model(x, y)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        train_s += time.monotonic() - t
        last = step + 1 == steps
        timeout = max_minutes and (time.monotonic() - t0) / 60 > max_minutes
        if (step + 1) % eval_every == 0 or last or timeout:
            r = {"step": step + 1, "tokens": (step + 1) * batch * block, "train_loss": round(float(loss), 4),
                 "val_loss": round(val_loss(model, data, eval_batches, batch, ctx), 4), "grad_norm": round(gn, 3),
                 "lr": lr_at(step, lr, warmup, steps), "train_tokens_per_s": round((step + 1) * batch * block / train_s, 1),
                 "minutes": round((time.monotonic() - t0) / 60, 2)}
            r["val_bpb"] = bpb(r["val_loss"], val_bytes_per_token)
            rows.append(r)
            with log.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
        if timeout:
            break
    final = {}
    if full_val:
        loss, n = full_val_loss(model, data.val, block, ctx)
        final = {"full_val_loss": round(loss, 4), "full_val_tokens": n, "full_val_bpb": bpb(loss, val_bytes_per_token)}
    return {**final, "vocab_size": cfg.vocab_size, "val_bytes_per_token": val_bytes_per_token,"name": name, "params": model.num_params(), "config": cfg.to_dict(), "bf16": use_bf16,
            "steps_done": rows[-1]["step"], "steps_planned": steps, "tokens": rows[-1]["tokens"],
            "final_val_loss": rows[-1]["val_loss"], "best_val_loss": min(r["val_loss"] for r in rows),
            "train_tokens_per_s": rows[-1]["train_tokens_per_s"], "eval_batches": eval_batches,
            "batch": batch, "block": block, "lr": lr, "warmup": warmup, "curve": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="work/build/pretrain")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--amp", default="auto")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=0, help="override the vocabulary size (data packed with another tokenizer)")
    ap.add_argument("--val-bytes-per-token", type=float, default=0, help="UTF-8 bytes per held-out token, for bits per byte")
    ap.add_argument("--train-bytes", type=float, default=0, help="set --steps from a training-text budget in bytes")
    ap.add_argument("--train-bytes-per-token", type=float, default=0)
    ap.add_argument("--full-val", action="store_true", help="final loss over the whole held-out split")
    a = ap.parse_args()
    if a.train_bytes:
        a.steps = math.ceil(a.train_bytes / a.train_bytes_per_token / (a.batch * a.block))
    res = run(a.name, a.data, a.steps, a.batch, a.block, a.lr, a.warmup, a.eval_every, a.eval_batches, a.amp,
              Path(a.out).with_suffix(".log.jsonl"), a.max_minutes, a.vocab or None, a.val_bytes_per_token or None,
              a.full_val)
    res["train_bytes_per_token"] = a.train_bytes_per_token or None
    res["host_cpu"] = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()

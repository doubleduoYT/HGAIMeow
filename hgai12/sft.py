"""SFT of a 105M (hgai12) pretraining checkpoint with the 26M line's SFT data, chat format and loss
(hgai11.train.SFTData: encode_dialogue, loss on assistant replies only, mix.json family weights), so a
milestone (hgai12_pretrain.tokens250M.pt, ...) can be compared with the 26M models on the same scorers.

    python -m hgai12.sft --init hgai12_pretrain.tokens250M.pt --tokenizer hgai11_spm.model \
        --data work/build/sft --out out --steps 3000 --lr 1e-4 --batch 8 --block 512
    python -m hgai12.sft --export out/hgai12_sft.last.pt --npz out/hgai12_int8.npz    # numpy INT8 runtime

Resumable: out/hgai12_sft.last.pt holds model, optimizer, step and RNG state; running the same command again
continues it. The checkpoint carries the tokenizer, so the export needs nothing else. Research only: the result
is never released or deployed by this module.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from hgai11.tokenizer import Tokenizer
from hgai11.train import SFTData, cpu_amp_enabled
from hgai12.model import Config12, HGAI12LM

VERSION = "hgai12-sft"


def lr_at(step, lr, warmup, total, min_ratio=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def save(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def val_loss(model, data, batches, bs, dev, ctx):
    if not data.sets.get("val"):
        return None
    rng = np.random.default_rng(1234)
    model.eval()
    out = []
    with torch.no_grad():
        for _ in range(batches):
            x, y = data.batch("val", bs, rng)
            with ctx:
                _, l = model(x.to(dev), y.to(dev))
            out.append(float(l.float()))
    model.train()
    return float(np.mean(out))


def export(ckpt: str, npz: str, quant: str = "int8") -> dict:
    """The numpy runtime format (hgai11.npmodel.export_npz; hgai12.npmodel.NumpyLM12 reads the GQA layout)."""
    from hgai11.npmodel import export_npz
    return export_npz(ckpt, npz, quant=quant)


def main(argv=None) -> dict | None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="hgai12 pretraining checkpoint (milestone or last)")
    ap.add_argument("--tokenizer", help="the 32K SentencePiece model of the pretraining corpus")
    ap.add_argument("--data", help="SFT directory (train.jsonl, val.jsonl, mix.json): the 26M line's merged set")
    ap.add_argument("--out", default="out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--keep-every", type=int, default=1000)
    ap.add_argument("--max-epochs", type=float, default=6.0)
    ap.add_argument("--max-minutes", type=float, default=280)
    ap.add_argument("--amp", default="auto")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--export", help="only export this SFT checkpoint to --npz")
    ap.add_argument("--npz")
    ap.add_argument("--quant", default="int8", choices=["int8", "int4", "fp16"])
    a = ap.parse_args(argv)
    if a.export:
        r = export(a.export, a.npz, a.quant)
        print(json.dumps(r, default=str))
        return r
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "hgai12_sft.last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        tok_bytes = ck["tokenizer"]
        cfg = Config12(**ck["config"])
    else:
        ck = None
        init = torch.load(a.init, map_location="cpu", weights_only=False)
        tok_bytes = Path(a.tokenizer).read_bytes()
        cfg = Config12(**{**init["config"], "dropout": 0.0})
    tok = Tokenizer(model_proto=tok_bytes)
    if tok.vocab_size != cfg.vocab_size:
        raise SystemExit(f"tokenizer has {tok.vocab_size} pieces, the model {cfg.vocab_size}")
    block = min(a.block, cfg.block_size)
    model = HGAI12LM(cfg)
    model.load_state_dict({k: v.float() for k, v in (ck or init)["model"].items()})
    model.to(dev)
    opt = model.optimizer(a.lr)
    rng = np.random.default_rng(0)
    data = SFTData(a.data, tok, block, planned_samples=a.steps * a.batch, max_epochs=a.max_epochs)
    step, best = 0, float("inf")
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck.get("best_val", float("inf"))
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        data.seen = ck.get("seen", {})
        init_meta = ck.get("init")
    else:
        init_meta = {"path": str(a.init), "step": init.get("step"), "tokens": init.get("tokens"),
                     "version": init.get("version")}
    if dev.type == "cuda":
        half = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ctx = torch.autocast("cuda", dtype=half) if a.amp != "fp32" else nullcontext()
        scaler = torch.amp.GradScaler("cuda") if a.amp != "fp32" and half == torch.float16 else None
    else:
        ctx = torch.autocast("cpu", dtype=torch.bfloat16) if cpu_amp_enabled(a.amp) else nullcontext()
        scaler = None
    log = (out / "sft_log.jsonl").open("a")

    def checkpoint(path):
        save(path, {"model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg.to_dict(), "step": step,
                    "best_val": best, "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "seen": data.seen, "tokenizer": tok_bytes, "version": VERSION, "mode": "sft", "init": init_meta,
                    "plan": {"steps": a.steps, "lr": a.lr, "warmup": a.warmup, "batch": a.batch, "block": block},
                    "tokens_seen": step * a.batch * block, "approved": None, "profile": "pi-ml"})

    t0 = time.monotonic()
    model.train()
    stop = "steps"
    while step < a.steps:
        if (time.monotonic() - t0) / 60 > a.max_minutes:
            stop = "time"
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr, a.warmup, a.steps)
        x, y = data.batch("train", a.batch, rng)
        with ctx:
            _, l = model(x.to(dev), y.to(dev))
        (scaler.scale(l) if scaler else l).backward()
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "train_loss": round(float(l.detach().float()), 4)}
        if step % a.eval_every == 0 or step == a.steps:
            v = val_loss(model, data, a.eval_batches, a.batch, dev, ctx)
            rec["val_loss"] = v
            if v is not None and v < best:
                best = v
                checkpoint(out / "hgai12_sft.pt")
            checkpoint(last)
        if a.keep_every and step % a.keep_every == 0:
            checkpoint(out / f"hgai12_sft.step{step}.pt")
        log.write(json.dumps(rec) + "\n")
        log.flush()
    log.close()
    checkpoint(last)
    status = {"step": step, "steps": a.steps, "stop": stop, "best_val": best, "init": init_meta,
              "params": model.num_params(), "device": str(dev), "minutes": round((time.monotonic() - t0) / 60, 1)}
    (out / "sft_status.json").write_text(json.dumps(status, indent=1, default=str))
    print(json.dumps(status, default=str))
    return status


if __name__ == "__main__":
    main()

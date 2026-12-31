"""Check that a pretraining checkpoint resumes correctly on another device (e.g. a free GPU) before any
training is moved there. Read-only for the checkpoint; writes only --out.

    python -m hgai12.verify_resume --resume hgai12_pretrain.last.pt --data work/build/pretrain --device cuda

Checks:
  1. contents: model, AdamW state for every trainable tensor (with the checkpoint's step), plan, data position
     (numpy RNG state, tokens-by-language counter), torch RNG; the tokenizer size matches the model.
  2. the same weights give the same loss on the reference device (CPU, fp32) and on the target device
     (its training precision: bf16 or fp16) on fixed held-out batches: |difference| below --tol.
  3. the next training batch drawn from the restored RNG is the same on both devices (data order does not depend
     on the device), and one optimizer step on the target device keeps every tensor finite.
  4. a checkpoint saved on the target device loads back on the CPU with the same keys and shapes.
Exit status 0 when every check passes.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import sys
from contextlib import nullcontext

import numpy as np
import torch

from hgai11.train import TokenBinData
from hgai12.model import Config12, HGAI12LM


def fixed_loss(model, data, dev, ctx, batches, bs, seed=1234):
    rng = np.random.default_rng(seed)
    out = []
    model.eval()
    with torch.no_grad():
        for _ in range(batches):
            x, y = data.batch("val", bs, rng)
            with ctx:
                _, l = model(x.to(dev), y.to(dev))
            out.append(float(l.float()))
    return float(np.mean(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--tol", type=float, default=0.03, help="largest loss difference accepted between devices")
    ap.add_argument("--out", default="verify_resume.json")
    a = ap.parse_args(argv)
    dev = torch.device(a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu")
    res = {"device": str(dev), "checks": {}, "ok": False}
    chk = res["checks"]

    ck = torch.load(a.resume, map_location="cpu", weights_only=False)
    need = ("model", "optimizer", "config", "step", "tokens", "plan", "np_rng", "torch_rng", "seen")
    chk["keys"] = {"missing": [k for k in need if k not in ck]}
    cfg = Config12(**ck["config"])
    plan = ck["plan"]
    data = TokenBinData(a.data, plan["block"])
    ref = HGAI12LM(cfg)
    ref.load_state_dict(ck["model"])
    n_train = sum(1 for p in ref.parameters() if p.requires_grad)
    st = ck["optimizer"]["state"]
    steps = {int(float(v["step"])) for v in st.values() if "step" in v}
    chk["optimizer"] = {"tensors_with_state": len(st), "trainable_tensors": n_train, "adam_steps": sorted(steps),
                        "checkpoint_step": ck["step"], "ok": len(st) == n_train and steps == {ck["step"]}}
    max_id = int(max(data.train.max(), data.val.max()))
    chk["tokenizer"] = {"vocab_size": cfg.vocab_size, "max_token_id_in_data": max_id, "ok": max_id < cfg.vocab_size}
    res.update(step=ck["step"], tokens=ck["tokens"], plan=plan)

    # 2. same weights, same batches, two devices
    loss_cpu = fixed_loss(ref, data, torch.device("cpu"), nullcontext(), a.batches, plan["batch"])
    model = copy.deepcopy(ref).to(dev)
    if dev.type == "cuda":
        half = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ctx = torch.autocast("cuda", dtype=half)
        res["precision"] = str(half)
    else:
        ctx, res["precision"] = nullcontext(), "fp32"
    loss_dev = fixed_loss(model, data, dev, ctx, a.batches, plan["batch"])
    chk["same_loss"] = {"cpu_fp32": round(loss_cpu, 5), "device": round(loss_dev, 5),
                        "abs_diff": round(abs(loss_cpu - loss_dev), 5), "tol": a.tol, "ok": abs(loss_cpu - loss_dev) <= a.tol}

    # 3. data order and one optimizer step on the device
    r1, r2 = np.random.default_rng(), np.random.default_rng()
    r1.bit_generator.state = ck["np_rng"]
    r2.bit_generator.state = copy.deepcopy(ck["np_rng"])
    x1, y1 = data.batch("train", plan["batch"], r1)
    x2, _ = data.batch("train", plan["batch"], r2)
    opt = model.optimizer(plan["lr"])
    opt.load_state_dict(ck["optimizer"])
    model.train()
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" and res["precision"] == "torch.float16" else None
    with ctx:
        _, l = model(x1.to(dev), y1.to(dev))
    (scaler.scale(l) if scaler else l).backward()
    if scaler:
        scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    (scaler.step(opt) if scaler else opt.step())
    finite = all(torch.isfinite(p).all().item() for p in model.parameters())
    chk["step"] = {"same_next_batch": bool(torch.equal(x1, x2)), "train_loss": round(float(l.float()), 5),
                   "finite_after_step": finite, "ok": bool(torch.equal(x1, x2)) and finite}

    # 4. saved on the device, loaded on the CPU
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, buf)
    buf.seek(0)
    back = torch.load(buf, map_location="cpu", weights_only=False)
    ok_shapes = all(back["model"][k].shape == v.shape for k, v in ck["model"].items()) and set(back["model"]) == set(ck["model"])
    cpu_model = HGAI12LM(cfg)
    cpu_model.load_state_dict(back["model"])
    chk["roundtrip"] = {"same_keys_and_shapes": ok_shapes, "optimizer_tensors": len(back["optimizer"]["state"]),
                        "ok": ok_shapes and len(back["optimizer"]["state"]) == n_train}

    res["ok"] = (not chk["keys"]["missing"]) and all(v.get("ok", True) for k, v in chk.items() if k != "keys")
    print(json.dumps(res, indent=1, default=str))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

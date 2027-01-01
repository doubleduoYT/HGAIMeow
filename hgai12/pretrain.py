"""Resumable pretraining of the next-generation model (E-gqa7-896x10, 105.53M parameters, 32K tokenizer).

Separate track: nothing here touches the 26.45M line, its checkpoints or the deployed service.

A session trains until `--max-minutes` and saves:
- `hgai12_pretrain.last.pt`: model, optimizer, step, token count, RNG states and the plan. The next session
  resumes from it exactly.
- `hgai12_pretrain.pt`: the lowest held-out loss so far.
- `hgai12_pretrain.tokens{N}M.pt` (model only, bf16): a milestone every `--keep-every-tokens`, kept for
  later comparison.
- `pretrain.log.jsonl`: one line per evaluation (loss, bits per byte, tokens by language, tokens/s, epochs).

The plan is in tokens (target 2B). Steps follow from batch x block. An `--max-epochs` guard stops before the
corpus repeats too often: the V12 corpus holds 220.8M unique tokens, so 2B tokens would be about 9 epochs.

Changing the corpus between sessions (`--data-version`, e.g. V12 -> V13, docs/NEXTGEN_DATA_SWITCH.md):
- Allowed only when the new corpus extends the one the checkpoint was trained on (its first tokens are the old
  corpus, meta.json "expansion.base_train_tokens") and the tokenizer is the same.
- Model, optimizer, step, token count, learning-rate schedule (plan: lr, warmup, total_steps) and both RNG
  states carry over unchanged. The sampler keeps no position or permutation state: each window start is drawn
  from the numpy generator, so the restored generator simply draws over the longer file.
- Balanced sampling: the old part and the appended part become two spans with fixed weights, chosen at the switch
  so both reach the same expected number of passes at the token target. The weights and the switch point are
  stored in the plan and reused by every later session.
- Each milestone (`--keep-every-tokens`) also logs the held-out loss per language (`<prefix>.val.<lang>.bin`)
  and the tokens trained per language, in total and since the switch (`milestones.jsonl`).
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

from hgai11.langs import LANGS
from hgai11.train import TokenBinData, cpu_amp_enabled
from hgai12.archcalc import CANDIDATES, NEXTGEN, V11_PI
from hgai12.model import Config12, HGAI12LM
from hgai12.pilot import bpb, val_loss


def lr_at(step, lr, warmup, total, min_ratio=0.1):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def machine_info(dev=None) -> dict:
    """What the session ran on: CPU model, logical CPUs, native bf16, GPU name."""
    from hgai11.train import cpu_has_native_bf16
    cpu = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    info = {"cpu": cpu, "logical_cpus": os.cpu_count(), "native_bf16": cpu_has_native_bf16()}
    if dev is not None and getattr(dev, "type", "") == "cuda":
        info["gpu"] = torch.cuda.get_device_name(dev)
    return info


def balance_weights(old_tokens: int, new_tokens: int, target: int, trained: int, seen_old: int) -> list:
    """Weights of the (old, appended) spans that give both the same expected passes at the target.

    After the switch the remaining target - trained tokens are split w_old : 1 - w_old. Passes at the target:
    old (seen_old + w_old * rest) / old_tokens, appended (1 - w_old) * rest / new_tokens; equal when
    w_old = (P * old_tokens - seen_old) / rest with P = target / (old_tokens + new_tokens), clipped to [0, 1]."""
    rest = max(1, target - trained)
    p = target / (old_tokens + new_tokens)
    w = min(1.0, max(0.0, (p * old_tokens - seen_old) / rest))
    return [w, 1.0 - w]


@torch.no_grad()
def loss_by_lang(model, prefix, block, batches, bs, ctx, device=None, seed=1234) -> dict:
    """Held-out loss per language on <prefix>.val.<lang>.bin: the same windows every time (fixed seed)."""
    out = {}
    model.eval()
    for lang in LANGS:
        f = Path(f"{prefix}.val.{lang}.bin")
        if not f.exists():
            continue
        v = np.memmap(f, dtype=np.uint16, mode="r")
        if len(v) < 4 * (block + 1):
            continue
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(batches):
            ix = rng.integers(0, len(v) - block - 1, size=bs)
            x = torch.from_numpy(np.stack([v[i:i + block] for i in ix]).astype(np.int64))
            y = torch.from_numpy(np.stack([v[i + 1:i + 1 + block] for i in ix]).astype(np.int64))
            if device is not None:
                x, y = x.to(device), y.to(device)
            with ctx:
                losses.append(float(model(x, y)[1]))
        out[lang] = round(float(np.mean(losses)), 4)
    model.train()
    return out


def save(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="E-gqa7-896x10")
    ap.add_argument("--data", required=True, help="packed corpus prefix (<prefix>.train.bin / .val.bin)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="", help="a hgai12_pretrain.last.pt to continue from")
    ap.add_argument("--target-tokens", type=float, default=2e9)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--keep-every-tokens", type=float, default=250e6)
    ap.add_argument("--max-epochs", type=float, default=4.0)
    ap.add_argument("--max-minutes", type=float, default=280)
    ap.add_argument("--amp", default="auto")
    ap.add_argument("--bytes-per-token", type=float, default=3.8222, help="UTF-8 bytes per token of the held-out text")
    ap.add_argument("--max-steps-this-session", type=int, default=0, help="for tests")
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="split each step's batch into micro-batches of this size (gradient accumulation): the plan's batch, "
                         "data draws and schedule stay the same; only memory and speed change. 0 = the whole batch at once")
    ap.add_argument("--threads", type=int, default=0, help="torch intra-op threads (0 = torch's default)")
    ap.add_argument("--device", default="cpu", help="cpu, cuda or auto. A checkpoint moves between devices unchanged")
    ap.add_argument("--data-version", default="v12", help="name of the corpus in --data (recorded in the plan)")
    ap.add_argument("--balance", choices=["passes", "uniform"], default="passes",
                    help="after a corpus expansion: equal expected passes of the old and appended parts at the target "
                         "(passes), or uniform over all tokens (uniform)")
    ap.add_argument("--lang-eval-batches", type=int, default=8, help="batches per language for the milestone evaluation")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available()) else "cpu")
    micro = a.micro_batch or a.batch
    if a.batch % micro:
        raise SystemExit(f"--micro-batch {micro} must divide --batch {a.batch}")
    arch = {x.name: x for x in CANDIDATES + [V11_PI] + NEXTGEN}[a.arch]
    data = TokenBinData(a.data, a.block)
    unique = int(len(data.train))
    total_steps = math.ceil(a.target_tokens / (a.batch * a.block))
    epoch_cap_steps = math.floor(a.max_epochs * unique / (a.batch * a.block))

    torch.manual_seed(0)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        cfg = Config12(**ck["config"])
        model = HGAI12LM(cfg)
        model.load_state_dict(ck["model"])
        model.to(dev)
        opt = model.optimizer(a.lr)
        opt.load_state_dict(ck["optimizer"])
        step, tokens, best = ck["step"], ck["tokens"], ck.get("best_val", float("inf"))
        plan = ck["plan"]
        if (plan["batch"], plan["block"]) != (a.batch, a.block):
            raise SystemExit(f"batch/block differ from the plan {plan}: resume with the same values")
        rng = np.random.default_rng()
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        data.seen[:] = np.asarray(ck.get("seen", data.seen))
        total_steps = plan["total_steps"]
        switched = apply_data(plan, data, a, step, tokens, ck)
    else:
        cfg = Config12(**{**arch.model_kwargs(), "block_size": a.block})
        model = HGAI12LM(cfg).to(dev)
        opt = model.optimizer(a.lr)
        step, tokens, best = 0, 0, float("inf")
        rng = np.random.default_rng(0)
        plan = {"arch": a.arch, "target_tokens": int(a.target_tokens), "batch": a.batch, "block": a.block, "lr": a.lr,
                "warmup": a.warmup, "total_steps": total_steps, "unique_train_tokens": unique,
                "data": {"version": a.data_version, "train_tokens": unique}}
        switched = False
    scaler = None
    if dev.type == "cuda":
        # bf16 where the GPU has it (A100, L4, ...); fp16 with loss scaling on older ones (T4, P100).
        half = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_bf16 = half == torch.bfloat16
        ctx = torch.autocast("cuda", dtype=half) if a.amp != "fp32" else nullcontext()
        if a.amp != "fp32" and half == torch.float16:
            scaler = torch.amp.GradScaler("cuda")
            if a.resume and ck.get("grad_scaler"):
                scaler.load_state_dict(ck["grad_scaler"])
    else:
        use_bf16 = cpu_amp_enabled(a.amp)
        ctx = torch.autocast("cpu", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    log = out / "pretrain.log.jsonl"
    t0 = time.monotonic()
    train_s, steps_here = 0.0, 0
    stop = None
    print(json.dumps({"start_step": step, "tokens": tokens, "total_steps": total_steps, "epoch_cap_steps": epoch_cap_steps,
                      "params": model.num_params(), "bf16": use_bf16, "threads": torch.get_num_threads(),
                      "micro_batch": micro, "device": str(dev), "machine": machine_info(dev)}), flush=True)

    def checkpoint():
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg.to_dict(), "step": step,
                 "tokens": tokens, "best_val": best, "plan": plan, "np_rng": rng.bit_generator.state,
                 "torch_rng": torch.get_rng_state(), "seen": data.seen.tolist(), "version": "hgai12-pretrain",
                 "grad_scaler": scaler.state_dict() if scaler else None,
                 "seen_region": None if data.seen_region is None else data.seen_region.tolist()}
        save(out / "hgai12_pretrain.last.pt", state)

    def by_lang_since_switch():
        at = (plan.get("data") or {}).get("tokens_by_lang_at_switch")
        now = data.tokens_by_lang() or {}
        return None if at is None else {k: v - int(at.get(k, 0)) for k, v in now.items()}

    def data_record():
        d = plan.get("data") or {}
        r = {"data": d.get("version"), "tokens_by_lang": data.tokens_by_lang()}
        if data.seen_region is not None:
            r["tokens_by_span"] = dict(zip(d.get("span_names", []), data.seen_region.tolist()))
            r["tokens_by_lang_since_switch"] = by_lang_since_switch()
        return r

    def milestone_eval(kind):
        row = {"event": kind, "step": step, "tokens": tokens, **data_record(),
               "val_loss_by_lang": loss_by_lang(model, a.data, a.block, a.lang_eval_batches, micro, ctx, device=dev)}
        for f in (log, out / "milestones.jsonl"):
            with f.open("a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    if switched:
        milestone_eval("data_switch")   # the starting point on the new corpus, before any step on it

    while True:
        if step >= total_steps:
            stop = "target"
            break
        if step >= epoch_cap_steps:
            stop = "epoch_cap"
            break
        if (time.monotonic() - t0) / 60 > a.max_minutes:
            stop = "time"
            break
        if a.max_steps_this_session and steps_here >= a.max_steps_this_session:
            stop = "test"
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr if not a.resume else plan["lr"], plan["warmup"], total_steps)
        t = time.monotonic()
        x, y = data.batch("train", a.batch, rng)
        x, y = x.to(dev), y.to(dev)
        n_micro = a.batch // micro
        loss_sum = 0.0
        for i in range(n_micro):
            with ctx:
                _, l = model(x[i * micro:(i + 1) * micro], y[i * micro:(i + 1) * micro])
            l = l / n_micro
            (scaler.scale(l) if scaler else l).backward()
            loss_sum += float(l.detach())
        loss = torch.tensor(loss_sum)
        if scaler:
            scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        train_s += time.monotonic() - t
        before = tokens
        step += 1
        steps_here += 1
        tokens += a.batch * a.block
        if step % a.eval_every == 0:
            v = val_loss(model, data, a.eval_batches, micro, ctx, device=dev, groups=a.batch // micro)
            r = {"step": step, "tokens": tokens, "epochs": round(tokens / unique, 3), "train_loss": round(float(loss), 4),
                 "val_loss": round(v, 4), "val_bpb": bpb(v, a.bytes_per_token), "grad_norm": round(gn, 3),
                 "lr": round(opt.param_groups[0]["lr"], 7), "tokens_per_s": round(steps_here * a.batch * a.block / train_s, 1),
                 "minutes": round((time.monotonic() - t0) / 60, 2), **data_record(),
                 "device": str(dev), "threads": torch.get_num_threads(), "micro_batch": micro}
            with log.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(json.dumps(r, ensure_ascii=False), flush=True)
            if v < best:
                best = v
                save(out / "hgai12_pretrain.pt", {"model": model.state_dict(), "config": cfg.to_dict(), "step": step,
                                                  "tokens": tokens, "val_loss": v, "version": "hgai12-pretrain"})
        if a.keep_every_tokens and int(tokens // a.keep_every_tokens) > int(before // a.keep_every_tokens):
            m = int(tokens // 1e6)
            ev = milestone_eval("milestone")
            save(out / f"hgai12_pretrain.tokens{m}M.pt",
                 {"model": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, "config": cfg.to_dict(),
                  "step": step, "tokens": tokens, "version": "hgai12-pretrain-milestone", "eval": ev,
                  "data": plan.get("data")})
        if step % 2000 == 0:
            checkpoint()   # bounded loss if the runner dies mid-session
    checkpoint()
    done = stop in ("target", "epoch_cap")
    status = {"step": step, "tokens": tokens, "epochs": round(tokens / unique, 3), "total_steps": total_steps,
              "stop": stop, "done": done, "best_val": None if best == float("inf") else round(best, 4),
              "best_val_bpb": None if best == float("inf") else bpb(best, a.bytes_per_token),
              "tokens_per_s": round(steps_here * a.batch * a.block / train_s, 1) if train_s else None,
              "steps_this_session": steps_here, **data_record(),
              "device": str(dev), "threads": torch.get_num_threads(), "micro_batch": micro, "bf16": use_bf16,
              "machine": machine_info(dev)}
    (out / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return status


def apply_data(plan: dict, data: TokenBinData, a, step: int, tokens: int, ck: dict) -> bool:
    """Bring the plan's data record up to date with the corpus in --data; True when this session switches corpus.

    Same corpus: restore the spans and their weights (if an earlier session switched). A longer corpus that extends
    the old one: record the switch, fix the span weights, keep every other part of the plan."""
    unique = int(len(data.train))
    d = plan.get("data") or {"version": "v12", "train_tokens": int(plan["unique_train_tokens"])}
    meta = json.loads(Path(data.meta_path).read_text()) if Path(data.meta_path).exists() else {}
    if d["train_tokens"] == unique:
        if a.data_version != d["version"]:
            raise SystemExit(f"--data-version {a.data_version} but the checkpoint trains on {d['version']} "
                             f"({unique:,} tokens): same corpus, same name")
        plan["data"] = d
        if d.get("spans"):
            data.set_regions(d["spans"], d["weights"])
            if ck.get("seen_region") is not None:
                data.seen_region[:] = np.asarray(ck["seen_region"])
        return False
    base = int((meta.get("expansion") or {}).get("base_train_tokens", -1))
    if base != d["train_tokens"] or unique <= base:
        raise SystemExit(f"{a.data} ({unique:,} tokens, base {base:,}) does not extend the corpus the checkpoint "
                         f"trained on ({d['version']}, {d['train_tokens']:,} tokens)")
    if a.data_version == d["version"]:
        raise SystemExit(f"the corpus changed: name it with --data-version (checkpoint: {d['version']})")
    if d.get("spans"):
        raise SystemExit("a second expansion is not supported yet: extend apply_data first")
    spans = [[0, base], [base, unique]]
    # Every token trained so far came from the old corpus (it was the whole file).
    weights = (balance_weights(base, unique - base, int(plan["target_tokens"]), tokens, tokens) if a.balance == "passes"
               else [base / unique, (unique - base) / unique])
    plan.setdefault("data_history", []).append({**d, "until_step": step, "until_tokens": tokens})
    plan["data"] = {"version": a.data_version, "train_tokens": unique, "base_train_tokens": base,
                    "switch_step": step, "switch_tokens": tokens, "balance": a.balance,
                    "spans": spans, "span_names": [d["version"], f"{a.data_version}-added"], "weights": weights,
                    "tokens_by_lang_at_switch": data.tokens_by_lang() or {},
                    "tokens_by_lang_in_corpus": (meta.get("tokens_by_lang") or {}).get("train")}
    plan["unique_train_tokens"] = unique
    data.set_regions(spans, weights)
    print(json.dumps({"data_switch": plan["data"]}, ensure_ascii=False), flush=True)
    return True


if __name__ == "__main__":
    main()

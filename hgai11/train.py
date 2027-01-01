"""Trainer for pretraining (packed token bins) and chat SFT (masked dialogues).

Features: gradient accumulation, warmup + cosine LR, bf16/fp16 autocast on
CUDA, gradient clipping, periodic held-out eval, best/last checkpoints,
exact resume (model/optimizer/step/RNG), and a wall-clock budget so long runs
can be chained across GitHub Actions jobs.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import VERSION
from .chat_format import encode_dialogue, to_training_example
from .model import HGAILM, ModelConfig, make_config
from .tokenizer import Tokenizer


@dataclass
class TrainArgs:
    mode: str  # "pretrain" | "sft"
    out: str
    tokenizer: str | None = None
    data: str | None = None          # pretrain: bin prefix; sft: directory with train/val jsonl
    preset: str = "pi"
    init: str | None = None          # SFT starts from a pretrained checkpoint
    resume: bool = False
    steps: int = 1000
    batch_size: int = 16
    grad_accum: int = 1
    block_size: int | None = None
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup: int = 100
    weight_decay: float = 0.1
    dropout: float = 0.0
    eval_every: int = 200
    eval_batches: int = 20
    seed: int = 1337
    device: str = "auto"
    threads: int = 0
    max_minutes: float = 0.0
    time_schedule: bool = False     # cosine LR over --max-minutes instead of --steps
    log: str | None = None
    save_every_minutes: float = 0.0  # also write the resumable .last.pt between evals
    keep_every: int = 0              # keep a weights-only snapshot every N steps
    max_epochs: float = 0.0          # SFT: expected repeats of any example stay below this (0 = off)
    profile: str | None = None       # "pi" / "pi-ml": refuse a checkpoint, tokenizer or data of another profile
    cpu_amp: str = "off"             # "auto": bf16 autocast on CPUs with native bf16 (AMX/AVX512-BF16); "bf16"; "off"


# ---------------------------------------------------------------- checkpoints

def save_checkpoint(path, model, tok, step, extra=None, optimizer=None):
    state = {
        "version": VERSION,
        "config": model.cfg.to_dict(),
        "tokenizer": tok.proto,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "step": step,
        "profile": checkpoint_profile({}, tok),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    state.update(extra or {})
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("version") != VERSION:
        raise ValueError(f"{path} is not a {VERSION} checkpoint")
    tok = Tokenizer(model_proto=ck["tokenizer"])
    model = HGAILM(ModelConfig(**ck["config"]))
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return model.to(device), tok, ck


def checkpoint_profile(ck: dict, tok) -> str | None:
    """Profile stamped in the checkpoint, else the one its tokenizer size implies
    (checkpoints from before the stamp)."""
    from .profiles import profile_of_vocab
    return ck.get("profile") or profile_of_vocab(tok.vocab_size)


def data_profile(a: "TrainArgs") -> str | None:
    """Profile the training data was built for: the SFT directory's stats.json
    (written by sft-data --profile), or the vocabulary size in a pack's meta."""
    from .profiles import profile_of_vocab
    if not a.data:
        return None
    if a.mode == "sft":
        p = Path(a.data) / "stats.json"
        return json.loads(p.read_text(encoding="utf-8")).get("profile") if p.exists() else None
    p = Path(f"{a.data}.meta.json")
    if p.exists():
        v = json.loads(p.read_text(encoding="utf-8")).get("vocab_size")
        return profile_of_vocab(v) if v else None
    return None


def check_profile(a: "TrainArgs", ck: dict, tok, where: str):
    """A pi checkpoint must never continue as pi-ml (or the reverse): the
    tokenizers differ (16k vs 32k), so the weights would be trained against the
    wrong token ids. Checked for --init, --resume and new runs alike."""
    have = checkpoint_profile(ck, tok)
    want = a.profile or data_profile(a)
    data = data_profile(a)
    problems = []
    if a.profile and have and have != a.profile:
        problems.append(f"{where} is a {have} model ({tok.vocab_size} tokens) but --profile is {a.profile}")
    if data and have and data != have:
        problems.append(f"{a.data} was built for {data} but {where} is a {have} model")
    if problems:
        raise ValueError("; ".join(problems) + ". Start the run from the right profile's tokenizer or checkpoint.")
    return have or want


# ---------------------------------------------------------------- data

def data_identity(meta_path) -> str:
    """Short id of a packed corpus: its sizes and its validation tokens (cheap to hash)."""
    prefix = str(meta_path)[:-len(".meta.json")]
    h = hashlib.sha256()
    for part in ("train", "val"):
        p = Path(f"{prefix}.{part}.bin")
        h.update(f"{part}:{p.stat().st_size if p.exists() else -1};".encode())
    vp = Path(f"{prefix}.val.bin")
    if vp.exists():
        with open(vp, "rb") as f:
            h.update(f.read(1 << 22))
    return h.hexdigest()[:16]


def check_tokenizer(meta_path, tok):
    """Packed data must come from the model's own tokenizer (pi and pi-ml differ)."""
    p = Path(meta_path)
    if not p.exists():
        return
    want = json.loads(p.read_text(encoding="utf-8")).get("tokenizer_sha256")
    have = hashlib.sha256(tok.proto).hexdigest()
    if want and want != have:
        raise ValueError(f"{p.parent}: data was packed with another tokenizer ({want[:12]}) than the model's "
                         f"({have[:12]}). A pi checkpoint cannot be continued on pi-ml data (or the reverse): "
                         "start a new run for that profile instead of --init/--resume.")


class TokenBinData:
    def __init__(self, prefix, block_size):
        self.train = np.memmap(f"{prefix}.train.bin", dtype=np.uint16, mode="r")
        self.val = np.memmap(f"{prefix}.val.bin", dtype=np.uint16, mode="r")
        self.block = block_size
        if len(self.train) <= block_size + 1:
            raise ValueError("pretraining corpus is smaller than one block")
        # Need several distinct windows for a meaningful held-out estimate.
        self.val_is_train = len(self.val) < 4 * (block_size + 1)
        lp = Path(f"{prefix}.train.lang.bin")
        self.lang = np.memmap(lp, dtype=np.uint8, mode="r") if lp.exists() else None
        if self.lang is not None and len(self.lang) != len(self.train):
            raise ValueError(f"{lp} does not match {prefix}.train.bin; pack again")
        self.meta_path = f"{prefix}.meta.json"
        self.seen = np.zeros(256, dtype=np.int64)  # tokens trained on, by language code
        self.regions = None   # optional weighted spans of train (set_regions); None = uniform over the whole file
        self.seen_region = None

    def set_regions(self, spans, weights):
        """Sample training windows span by span: span i = train[start:end] is chosen with probability weights[i],
        then a window uniformly inside it (no window crosses a span boundary). Used after a corpus expansion so
        the old part and the appended part reach the same number of passes (hgai12/pretrain.py)."""
        spans = [(int(a), int(b)) for a, b in spans]
        w = np.asarray(weights, dtype=np.float64)
        if len(spans) != len(w) or w.min() < 0 or w.sum() <= 0:
            raise ValueError("one non-negative weight per span")
        if any(b - a <= self.block + 1 or a < 0 or b > len(self.train) for a, b in spans):
            raise ValueError(f"spans must lie in the corpus and hold more than one block: {spans}")
        self.regions = (np.array([a for a, _ in spans], dtype=np.int64),
                        np.array([b - a - self.block - 1 for a, b in spans], dtype=np.int64), w / w.sum())
        if self.seen_region is None or len(self.seen_region) != len(spans):
            self.seen_region = np.zeros(len(spans), dtype=np.int64)

    def batch(self, split, bs, rng: np.random.Generator):
        data = self.train if split == "train" or self.val_is_train else self.val
        if split == "train" and self.regions is not None and data is self.train:
            starts, highs, p = self.regions
            r = rng.choice(len(p), size=bs, p=p)
            ix = starts[r] + rng.integers(0, highs[r])
            self.seen_region += np.bincount(r, minlength=len(p)) * self.block
        else:
            ix = rng.integers(0, len(data) - self.block - 1, size=bs)
        x = np.stack([data[i:i + self.block] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + self.block] for i in ix]).astype(np.int64)
        if split == "train" and self.lang is not None:
            for i in ix:
                self.seen += np.bincount(self.lang[i + 1:i + 1 + self.block], minlength=256)
        return torch.from_numpy(x), torch.from_numpy(y)

    def tokens_by_lang(self):
        from .langs import LANGS
        if self.lang is None:
            return None
        out = {LANGS[i]: int(self.seen[i]) for i in range(len(LANGS)) if self.seen[i]}
        if self.seen[255]:
            out["?"] = int(self.seen[255])
        return out

    def restore_counts(self, d):
        from .langs import LANGS
        for k, v in (d or {}).items():
            self.seen[LANGS.index(k) if k in LANGS else 255] = int(v)


class SFTData:
    """Chat examples. If the directory has mix.json ({family: weight}), training
    batches sample a source family by weight first, then an example in it, so
    small hand-written sets are not drowned out and need no duplication."""

    def __init__(self, directory, tok, block_size, planned_samples: int = 0, max_epochs: float = 0.0):
        from .langs import SYSTEM
        from .sft_data import family_of, read_jsonl
        self.pad = tok.pad
        self.sets = {}
        self.families = {}
        self.langs = {}
        self.unique_tokens = {}
        for split in ("train", "val"):
            p = Path(directory) / f"{split}.jsonl"
            recs = read_jsonl(p) if p.exists() else []
            exs = []
            fams = []
            langs = []
            for r in recs:
                # ko/en keep the original system prompts (pi compatibility); other languages get their own.
                # pi-ml records carry their own ko/en prompt (sft_data.build_sft, profile pi-ml).
                system = r.get("system") or SYSTEM.get(r.get("lang"))
                toks, mask = encode_dialogue(tok, r["messages"], r.get("context"), system=system,
                                             block_size=block_size + 1)
                x, y = to_training_example(toks, mask)
                if any(t != -100 for t in y):
                    exs.append((x, y))
                    fams.append(r.get("family") or family_of(r.get("source", "legacy")))
                    langs.append(r.get("reply_lang") or r.get("lang") or "?")
            self.sets[split] = exs
            self.families[split] = fams
            self.langs[split] = langs
        self.seen = {}
        self.mix_report = None
        if not self.sets["train"]:
            raise ValueError(f"no SFT training examples in {directory}")
        self.mix = None
        mp = Path(directory) / "mix.json"
        if mp.exists():
            weights = json.loads(mp.read_text(encoding="utf-8"))
            idx = {}
            for i, f in enumerate(self.families["train"]):
                idx.setdefault(f, []).append(i)
            fams = [f for f in weights if f in idx and weights[f] > 0]
            if fams:
                w = {f: float(weights[f]) for f in fams}
                if max_epochs and planned_samples:
                    w = self.cap_epochs(w, idx, planned_samples, max_epochs)
                arr = np.array([w[f] for f in fams], dtype=np.float64)
                self.mix = (fams, arr / arr.sum(), {f: np.array(idx[f]) for f in fams})
                total = arr.sum()
                self.mix_report = {f: {"examples": len(idx[f]), "unique_target_tokens": self.unique_tokens.get(f),
                                       "weight": round(w[f] / total, 4),
                                       "expected_epochs": round(planned_samples * w[f] / total / len(idx[f]), 2)
                                       if planned_samples else None} for f in fams}

    def cap_epochs(self, w, idx, planned, max_epochs):
        """Extra limit on top of the 8x share cap (sft_data.mix_weights): a family
        may not be sampled more than `max_epochs` times its unique examples, nor
        more than `max_epochs` times its unique target tokens (repeated answers
        inside a family count once). Freed weight goes to the other families."""
        train = self.sets["train"]
        caps = {}
        for f, ids in idx.items():
            if f not in w:
                continue
            seen, uniq, tot = set(), 0, 0
            for i in ids:
                y = tuple(t for t in train[i][1] if t != -100)
                tot += len(y)
                if y not in seen:
                    seen.add(y)
                    uniq += len(y)
            self.unique_tokens[f] = uniq
            mean = tot / max(1, len(ids))
            by_count = max_epochs * len(ids) / planned
            by_tokens = max_epochs * uniq / max(1.0, planned * mean)
            caps[f] = min(by_count, by_tokens)
        from .sft_data import cap_shares
        return cap_shares(w, caps)

    def _pick(self, split, bs, rng):
        pool = self.sets[split] or self.sets["train"]
        if split != "train" or self.mix is None:
            ix = [int(i) for i in rng.integers(0, len(pool), size=bs)]
        else:
            fams, w, idx = self.mix
            chosen = rng.choice(len(fams), size=bs, p=w)
            ix = [int(rng.choice(idx[fams[c]])) for c in chosen]
        if split == "train":
            for i in ix:
                lang = self.langs["train"][i]
                self.seen[lang] = self.seen.get(lang, 0) + sum(1 for t in pool[i][1] if t != -100)
        return [pool[i] for i in ix]

    def tokens_by_lang(self):
        return dict(self.seen)

    def restore_counts(self, d):
        self.seen = dict(d or {})

    def batch(self, split, bs, rng: np.random.Generator):
        picks = self._pick(split, bs, rng)
        T = max(len(x) for x, _ in picks)
        xb = torch.full((bs, T), self.pad, dtype=torch.long)
        yb = torch.full((bs, T), -100, dtype=torch.long)
        for i, (x, y) in enumerate(picks):
            xb[i, :len(x)] = torch.tensor(x)
            yb[i, :len(y)] = torch.tensor(y)
        return xb, yb


# ---------------------------------------------------------------- training

def cpu_has_native_bf16() -> bool:
    """bf16 matmuls are only faster than fp32 on CPUs with AMX or AVX512-BF16."""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return "amx_bf16" in flags or "avx512_bf16" in flags


def cpu_amp_enabled(mode: str) -> bool:
    return mode == "bf16" or (mode == "auto" and cpu_has_native_bf16())


def lr_at(step, a: TrainArgs, total, progress: float | None = None, seg_start: int = 0):
    """Warmup + cosine over [seg_start, total). seg_start > 0 marks a continuation
    segment: a run extended past its finished plan re-warms and decays over the
    new steps only, instead of jumping back into the middle of the old cosine."""
    step, total = step - seg_start, total - seg_start
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, total - a.warmup)) if progress is None else min(1.0, progress)
    return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(model, data, a: TrainArgs, device, ctx, seed):
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(a.eval_batches):
        x, y = data.batch("val", a.batch_size, rng)
        with ctx:
            _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses)


def train(a: TrainArgs, status=print):
    t0 = time.time()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    device = "cuda" if a.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    last_path = out.with_name(out.stem + ".last.pt")

    ck = None
    init_tokens = 0
    if a.resume and last_path.exists():
        model, tok, ck = load_checkpoint(last_path, device)
        check_profile(a, ck, tok, str(last_path))
        start, best = int(ck["step"]), float(ck.get("best_val", 1e9))
        status(f"resume from {last_path} step={start}")
    elif a.init:
        model, tok, init_ck = load_checkpoint(a.init, device)
        check_profile(a, init_ck, tok, str(a.init))
        from .model import Attention
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = a.dropout
            elif isinstance(m, Attention):
                m.dropout = a.dropout
        model.cfg.dropout = a.dropout
        start, best = 0, 1e9
        # Continued pretraining from a pretrained model counts tokens cumulatively.
        init_tokens = int(init_ck.get("tokens_seen", 0)) if init_ck.get("mode") == a.mode else 0
        status(f"init from {a.init} ({init_ck.get('mode')} step {init_ck.get('step')}, tokens {init_tokens:,} carried)")
    else:
        tok = Tokenizer(a.tokenizer)
        check_profile(a, {}, tok, str(a.tokenizer))
        overrides = {"dropout": a.dropout}
        if a.block_size:
            overrides["block_size"] = a.block_size
        model = HGAILM(make_config(a.preset, tok.vocab_size, **overrides)).to(device)
        start, best = 0, 1e9

    block = model.cfg.block_size
    planned = int(ck.get("total_steps", 0)) if ck else 0
    plan_steps = planned if planned > start else start + a.steps
    # Continuation segment: kept while the plan is unfinished, new once it is extended.
    seg_start = int(ck.get("lr_seg_start", 0)) if ck else 0
    if ck and a.resume and planned and planned <= start:
        seg_start = start
        status(f"extending a finished plan: new LR segment {start}->{plan_steps} (warmup {a.warmup}, peak {a.lr})")
    if a.mode == "pretrain":
        data = TokenBinData(a.data, block)
        check_tokenizer(data.meta_path, tok)
        data_id = data_identity(data.meta_path)
        if ck is not None and ck.get("data_id") != data_id and best < 1e9:
            # The best validation loss belongs to another validation set: comparing
            # against it would keep the best-model file at the old weights for ever.
            status(f"new pretraining data ({ck.get('data_id')} -> {data_id}): best_val {best:.4f} reset")
            best = 1e9
    else:
        data_id = None
        data = SFTData(a.data, tok, block, planned_samples=plan_steps * a.batch_size * a.grad_accum,
                       max_epochs=a.max_epochs)
        if data.mix_report:
            status("sft mix: " + json.dumps(data.mix_report, ensure_ascii=False))
    if ck and ck.get("tokens_by_lang"):
        data.restore_counts(ck["tokens_by_lang"])
    opt = model.optimizer(a.lr, a.weight_decay)
    if ck and "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
    rng = np.random.default_rng(a.seed + start)
    if ck and ck.get("np_rng"):
        rng.bit_generator.state = ck["np_rng"]

    amp_dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    if device == "cuda":
        ctx = torch.autocast("cuda", dtype=amp_dtype)
    elif cpu_amp_enabled(a.cpu_amp):   # fp32 master weights and optimizer; bf16 matmuls only
        ctx = torch.autocast("cpu", dtype=torch.bfloat16)
        status("cpu autocast bf16 on")
    else:
        ctx = nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))
    # A resumed run keeps its original LR plan; once that plan is finished,
    # --resume with --steps N extends it by N more steps.
    total = plan_steps
    timed = bool(a.time_schedule and a.max_minutes and not ck)
    if a.time_schedule and not timed:
        status("time schedule ignored (needs --max-minutes and a fresh run)")
    if timed:
        total = 10 ** 9  # decided by the clock
        t_train = None
    if getattr(data, "val_is_train", False):
        status("WARNING: validation split too small; val_loss below is measured on TRAINING data. "
               "Use a larger corpus or a smaller --val-every when packing.")
    status(f"{VERSION} {a.mode} params={model.num_params():,} block={block} device={device} "
           f"steps {start}->{total} tokens/step={a.batch_size * a.grad_accum * block:,}")
    log = open(a.log, "a", encoding="utf-8") if a.log else None
    model.train()
    step = start
    tokens_seen = int(ck.get("tokens_seen", 0)) if ck else init_tokens
    last_loss = float("nan")

    last_save = time.time()

    def checkpoint(final=False, val=None):
        nonlocal last_save
        extra = {"mode": a.mode, "best_val": best, "last_val": val, "total_steps": total, "data_id": data_id,
                 "tokens_seen": tokens_seen, "np_rng": rng.bit_generator.state, "train_args": vars(a),
                 "lr_seg_start": seg_start,
                 "tokens_by_lang": data.tokens_by_lang(), "sft_mix": getattr(data, "mix_report", None)}
        save_checkpoint(last_path, model, tok, step, extra, opt)
        last_save = time.time()

    # A terminated session (Colab disconnect, systemd stop, Ctrl-C) saves once before exiting.
    stop = {"signal": None}

    def _on_signal(signum, frame):
        stop["signal"] = signum

    import signal as _signal
    old_handlers = {}
    for sig in (_signal.SIGTERM, _signal.SIGINT):
        try:
            old_handlers[sig] = _signal.signal(sig, _on_signal)
        except ValueError:  # not in the main thread
            pass

    while step < total:
        if stop["signal"] is not None:
            checkpoint()
            status(f"stopped by signal {stop['signal']} at step {step}; saved {last_path}, resume with --resume")
            break
        progress = None
        if timed:
            if step == a.warmup:
                t_train = time.time()  # cosine phase measured from the end of warmup
            if t_train is not None:
                budget = a.max_minutes * 60 - (t_train - t0)
                progress = (time.time() - t_train) / max(1.0, budget)
                if progress >= 1.0:
                    total = step
                    break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a, total, progress, seg_start)
        loss_acc = 0.0
        for _ in range(a.grad_accum):
            x, y = data.batch("train", a.batch_size, rng)
            x, y = x.to(device), y.to(device)
            tokens_seen += int((y != -100).sum())
            with ctx:
                _, loss = model(x, y)
            scaler.scale(loss / a.grad_accum).backward()
            loss_acc += float(loss.detach()) / a.grad_accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        last_loss = loss_acc
        if a.keep_every and step % a.keep_every == 0:
            snap = out.with_name(f"{out.stem}.step{step}.pt")
            save_checkpoint(snap, model, tok, step, {"mode": a.mode, "tokens_seen": tokens_seen})
        if a.save_every_minutes and (time.time() - last_save) / 60 >= a.save_every_minutes:
            checkpoint()
        out_of_time = (not timed) and a.max_minutes and (time.time() - t0) / 60 > a.max_minutes
        if step % a.eval_every == 0 or step == total or out_of_time:
            val = evaluate(model, data, a, device, ctx, a.seed + 99)
            if val < best:
                best = val
                save_checkpoint(out, model, tok, step, {"mode": a.mode, "best_val": best, "tokens_seen": tokens_seen,
                                                        "tokens_by_lang": data.tokens_by_lang(), "data_id": data_id})
            rec = {"step": step, "train_loss": round(last_loss, 4), "val_loss": round(val, 4),
                   "best_val": round(best, 4), "lr": opt.param_groups[0]["lr"],
                   "tokens_seen": tokens_seen, "minutes": round((time.time() - t0) / 60, 2)}
            if data.tokens_by_lang():
                rec["tokens_by_lang"] = data.tokens_by_lang()
            status(json.dumps(rec))
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            checkpoint(val=val)
            if out_of_time:
                status(f"time budget reached at step {step}; resume with --resume")
                break
    if timed:
        total = step
        val = evaluate(model, data, a, device, ctx, a.seed + 99)
        if val < best:
            best = val
            save_checkpoint(out, model, tok, step, {"mode": a.mode, "best_val": best, "tokens_seen": tokens_seen})
        rec = {"step": step, "train_loss": round(last_loss, 4), "val_loss": round(val, 4), "best_val": round(best, 4),
               "lr": opt.param_groups[0]["lr"], "tokens_seen": tokens_seen,
               "minutes": round((time.time() - t0) / 60, 2), "final": True}
        status(json.dumps(rec))
        if log:
            log.write(json.dumps(rec) + "\n")
        checkpoint(val=val)
    if log:
        log.close()
    for sig, h in old_handlers.items():
        _signal.signal(sig, h)
    return {"step": step, "total_steps": total, "best_val": best, "last_loss": last_loss,
            "tokens_seen": tokens_seen, "params": model.num_params(), "checkpoint": str(out)}

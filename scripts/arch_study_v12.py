"""Track B architecture study: count, measure and compare ~100M configurations.

For each candidate (and the deployed 26.45M model as a reference):
  1. instantiate the PyTorch model and check the analytic parameter count;
  2. export random-initialised weights to the int8 npz runtime format;
  3. in a fresh process (so RSS is not polluted by torch): load with the numpy
     runtime, process a prompt and decode tokens, record peak RSS and timings;
  4. optionally time PyTorch training steps (tokens/s) for a duration estimate.
Random weights give the same memory and speed as trained ones; they say nothing
about quality (that needs the small-scale training runs).

Numbers are for the machine this runs on. They are NOT Raspberry Pi measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def rss_mb(field="VmRSS"):
    """VmRSS (current) or VmHWM (peak) of this process. Not ru_maxrss: Linux keeps
    that across exec, so a child started by a torch-loaded parent would report the
    parent's peak."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    return None


def measure_runtime(npz: str, prompt_tokens: int, new_tokens: int, threads: int, kernel: str) -> dict:
    """Runs in a child process: numpy only, no torch import."""
    import numpy as np
    from hgai12.npmodel import NumpyLM12
    assert "torch" not in sys.modules
    r0 = rss_mb()
    t0 = time.monotonic()
    lm = NumpyLM12(npz, weights="int8", threads=threads, kernel=kernel)
    load_s = time.monotonic() - t0
    r_load = rss_mb()
    rng = np.random.default_rng(0)
    prompt = [int(t) for t in rng.integers(5, lm.cfg.vocab_size, prompt_tokens)]
    # Greedy, so two kernels that compute the same logits produce the same tokens (the output-equality check).
    # The log-probabilities of the chosen tokens depend on every logit (softmax), so they fingerprint the logits
    # even when random weights repeat one token.
    gen = lm.generate(prompt, stop_ids=set(), max_new_tokens=new_tokens, seed=0, temperature=0, return_logprob=True)
    gen, logps = (gen if isinstance(gen, tuple) else (gen, None))
    gen = [int(t) for t in gen]
    logps = [round(float(x), 5) for x in (logps if isinstance(logps, (list, tuple)) else [logps] if logps is not None else [])]
    perf = dict(lm.last_perf)
    pss_load = pss_mb()
    # a second request reuses the preallocated cache: steady-state RSS
    lm.generate(prompt[:32], stop_ids=set(), max_new_tokens=16, seed=1)
    peak = rss_mb("VmHWM")
    native = lm.kernel
    neon = native.lib.hgai_neon() if native and hasattr(native.lib, "hgai_neon") else None
    return {"kernel": lm.kernel_name, "neon_compiled": bool(neon) if neon is not None else None,
            "kernel_threads": native.threads if native else None,
            "kernel_act_q8": native.act_q8 if native else None, "load_s": round(load_s, 2), "rss_start_mb": round(r0, 1),
            "rss_after_load_mb": round(r_load, 1), "rss_peak_mb": round(peak, 1),
            "rss_end_mb": round(rss_mb(), 1), "rss_anon_mb": round(rss_mb("RssAnon") or 0, 1), "rss_file_mb": round(rss_mb("RssFile") or 0, 1),
            "weights_mmap": bool(getattr(lm, "weights_mmap", False)), "prefill_kernel": lm.prefill_kernel,
            "prefill_calibration": lm.prefill_calibration,
            "prefill_threads": native.threads if native and lm.prefill_kernel == "native" and getattr(native, "has_mt_prefill", False) and native.prefill_mt else 1, "runtime_bytes_mb": {k: round(v / 2**20, 1) for k, v in lm.runtime_bytes().items()},
            "prompt_tokens": prompt_tokens, "prefill_s": perf["prefill_s"],
            "prefill_tokens_per_s": round(prompt_tokens / perf["prefill_s"], 1) if perf["prefill_s"] else None,
            "first_token_s": perf["first_token_s"], "decode_tokens_per_s": perf["tokens_per_s"],
            "new_tokens": perf["new_tokens"], "tokens_sha": hashlib.sha256(json.dumps(gen).encode()).hexdigest()[:16],
            "tokens_head": gen[:12], "logprobs_head": logps[:12], "pss_after_generate": pss_load, "pss_end": pss_mb(),
            "vm_swap_mb": round(rss_mb("VmSwap") or 0, 1), "kernel_src": os.environ.get("HGAI_KERNEL_SRC") or "current"}


def pss_mb():
    """Proportional set size of this process (shared file pages divided among their users), in MB:
    {"pss", "pss_anon", "pss_file", "swap_pss"} from /proc/self/smaps_rollup (Linux 4.14+), else None."""
    try:
        out = {}
        for line in open("/proc/self/smaps_rollup"):
            k, _, v = line.partition(":")
            if k in ("Pss", "Pss_Anon", "Pss_File", "SwapPss"):
                out[k.lower().replace("swappss", "swap_pss")] = round(int(v.split()[0]) / 1024, 1)
        return out or None
    except OSError:
        return None


def train_throughput(arch, batch: int, seq: int, steps: int, amp: str) -> dict:
    import torch
    from hgai12.model import Config12, HGAI12LM
    torch.manual_seed(0)
    m = HGAI12LM(Config12(**{**arch.model_kwargs(), "block_size": max(seq, arch.block_size)}))
    opt = m.optimizer(3e-4)
    x = torch.randint(0, arch.vocab_size, (batch, seq))
    use_bf16 = amp == "bf16"
    times = []
    for i in range(steps + 1):
        t = time.monotonic()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = m(x, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if i:  # first step is warm-up
            times.append(time.monotonic() - t)
    s = sorted(times)[len(times) // 2]
    return {"amp": amp, "batch": batch, "seq": seq, "median_step_s": round(s, 3),
            "tokens_per_s": round(batch * seq / s, 1), "threads": torch.get_num_threads()}


def cpu_info():
    info = {"machine": platform.machine(), "processor": platform.processor(), "cpus": os.cpu_count()}
    try:
        txt = Path("/proc/cpuinfo").read_text()
        for line in txt.splitlines():
            if line.startswith("model name"):
                info["model"] = line.split(":", 1)[1].strip()
                break
        info["avx512_bf16"] = "avx512_bf16" in txt
    except OSError:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/v12/arch_study.json")
    ap.add_argument("--only", nargs="*", help="candidate names (default: all + v11 reference)")
    ap.add_argument("--prompt-tokens", type=int, default=192)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1, help="runtime threads (Pi service uses 1)")
    ap.add_argument("--kernel", default="auto", choices=("auto", "numpy", "native"))
    ap.add_argument("--train-steps", type=int, default=0, help="time this many training steps per config (0 = skip)")
    ap.add_argument("--train-batch", type=int, default=4)
    ap.add_argument("--train-seq", type=int, default=1024)
    ap.add_argument("--amp", default="auto", choices=("auto", "fp32", "bf16"))
    ap.add_argument("--quants", default="int8", help="comma list of npz quantizations to measure (int8,int4)")
    ap.add_argument("--keep-npz", default=None, help="keep the exported .npz files in this directory")
    ap.add_argument("--measure-dir", default=None,
                    help="measure every .npz in this directory with the numpy runtime only (no torch: ARM boards, QEMU)")
    ap.add_argument("--_measure", nargs=5, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._measure:
        npz, pt, nt, th, k = a._measure
        print(json.dumps(measure_runtime(npz, int(pt), int(nt), int(th), k)))
        return
    if a.measure_dir:
        rows = []
        for npz in sorted(Path(a.measure_dir).glob("*.npz")):
            with __import__("numpy").load(npz, allow_pickle=False) as z:
                block = json.loads(bytes(z["config.json"]).decode())["block_size"]
            prompt = min(a.prompt_tokens, block - a.new_tokens - 1)
            p = subprocess.run([sys.executable, __file__, "--_measure", str(npz), str(prompt), str(a.new_tokens),
                                str(a.threads), a.kernel], capture_output=True, text=True, cwd=ROOT)
            row = {"file": npz.name, "mb": round(npz.stat().st_size / 2**20, 2)}
            if p.returncode:
                row["runtime_error"] = p.stderr[-2000:]
            else:
                row["runtime_measured"] = json.loads(p.stdout.strip().splitlines()[-1])
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        out = {"host": cpu_info(), "machine": platform.machine(), "python": platform.python_version(),
               "settings": {k: v for k, v in vars(a).items() if not k.startswith("_")},
               "note": "numpy runtime only. Measured on this host; not a Raspberry Pi unless the host is one. "
                       "Under QEMU user emulation only correctness is meaningful, not speed.",
               "results": rows}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        return

    import torch
    from hgai11.npmodel import export_npz
    from hgai12.archcalc import CANDIDATES, NEXTGEN, V11_PI, params, summary
    from hgai12.model import Config12, HGAI12LM
    cpu = cpu_info()
    amp = a.amp if a.amp != "auto" else ("bf16" if cpu.get("avx512_bf16") else "fp32")
    tp = ROOT / "data/build/hgai11_spm.model"
    tok = tp.read_bytes() if tp.exists() else b"placeholder (random token ids are used)"
    archs = [x for x in CANDIDATES + [V11_PI] + NEXTGEN if not a.only or x.name in a.only]
    results = []
    with tempfile.TemporaryDirectory() as d:
        for arch in archs:
            torch.manual_seed(0)
            m = HGAI12LM(Config12(**arch.model_kwargs()))
            n = m.num_params()
            assert n == params(arch)["total"], (arch.name, n, params(arch)["total"])
            row = summary(arch)
            row["params_measured"] = n
            ck = Path(d) / "c.pt"
            torch.save({"model": m.state_dict(), "config": m.cfg.to_dict(), "tokenizer": tok, "version": "hgai12-study"}, ck)
            del m
            if arch.tie_embeddings:
                for qi, quant in enumerate(a.quants.split(",")):
                    keep = Path(a.keep_npz) if a.keep_npz else None
                    if keep:
                        keep.mkdir(parents=True, exist_ok=True)
                    npz = (keep or Path(d)) / f"{arch.name}.{quant}.npz"
                    row[f"npz_{quant}_mb"] = export_npz(ck, npz, quant=quant)["mb"]
                    prompt = min(a.prompt_tokens, arch.block_size - a.new_tokens - 1)
                    p = subprocess.run([sys.executable, __file__, "--_measure", str(npz), str(prompt), str(a.new_tokens),
                                        str(a.threads), a.kernel], capture_output=True, text=True, cwd=ROOT)
                    key = "runtime_measured" if qi == 0 else f"runtime_measured_{quant}"
                    if p.returncode:
                        row[key.replace("measured", "error")] = p.stderr[-2000:]
                    else:
                        row[key] = json.loads(p.stdout.strip().splitlines()[-1])
                    if not keep:
                        npz.unlink()
            else:
                row["runtime_measured"] = None
                row["runtime_note"] = "untied head: numpy runtime not implemented; size from arithmetic only"
            ck.unlink()
            if a.train_steps:
                row["train_measured"] = train_throughput(arch, a.train_batch, a.train_seq if arch.block_size >= a.train_seq else arch.block_size,
                                                         a.train_steps, amp)
                tps = row["train_measured"]["tokens_per_s"]
                row["train_days_for_2B_tokens_one_runner"] = round(2e9 / tps / 86400, 1)
            results.append(row)
            print(json.dumps({k: row.get(k) for k in ("name", "params", "runtime_measured", "train_measured")}, ensure_ascii=False), flush=True)
    out = {"host": cpu, "python": platform.python_version(), "torch": torch.__version__,
           "settings": {k: v for k, v in vars(a).items() if not k.startswith("_")},
           "note": "Measured on this host only (not a Raspberry Pi). Random weights: memory and speed only, no quality.",
           "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

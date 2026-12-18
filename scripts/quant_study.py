#!/usr/bin/env python3
"""INT8 vs INT4 (vs FP32 reference) on the numpy runtime, without PyTorch.

For each .npz (one process each, so peak RSS is per file):
  - load time, peak RSS after load and after generation, weight bytes;
  - decode tokens/s (greedy, fixed prompts) and prompt-processing time;
  - teacher-forced top-1 agreement with the reference file: the reference model's own
    greedy continuation is fed to both models and the most likely next token is
    compared at every generated position;
  - mean KL(reference || candidate) over those positions.

    python scripts/quant_study.py --ref fp32.npz int8.npz int4.npz --out quant.json

Results are per machine: x86 or QEMU numbers are not Raspberry Pi numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ["안녕! 오늘 뭐 하고 놀까?", "What is the capital of France?", "猫はなぜ箱が好きなの？", "Расскажи короткую историю про кота.",
           "¿Cuánto es 12 más 7?", "Você gosta de música?", "你叫什么名字？", "幫我寫一句早安問候。"]


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1024 / (1024 if sys.platform == "darwin" else 1), 1)


def child(path: str, ref: str | None, new_tokens: int, kernel: str, act_q8: bool = False, threads: int = 1) -> dict:
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from hgai11.chat_format import encode_dialogue
    from hgai11.npmodel import NumpyLM
    from hgai11.tokenizer import Tokenizer

    t0 = time.perf_counter()
    m = NumpyLM(path, weights="int8", threads=1, kernel=kernel)
    load_s = time.perf_counter() - t0
    if m.kernel is not None and threads > 1:
        m.kernel.set_threads(threads)
    if act_q8 and (m.kernel is None or not m.kernel.set_act_q8(True)):
        raise SystemExit("--act-q8 needs the native kernel with act_quant")
    rss_load = _rss_mb()
    tok = Tokenizer(model_proto=m.tokenizer_proto)
    seqs = []
    for p in PROMPTS:
        ids, _ = encode_dialogue(tok, [{"role": "user", "content": p}], add_generation_prompt=True)
        seqs.append(list(ids))
    # decode speed (greedy)
    dec_tokens, dec_s, pre_s = 0, 0.0, 0.0
    for ids in seqs:
        cache = m.new_cache()
        t = time.perf_counter()
        logits = m.forward(ids, cache)
        pre_s += time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(new_tokens):
            nxt = int(np.argmax(logits))
            logits = m.forward([nxt], cache)
            dec_tokens += 1
        dec_s += time.perf_counter() - t
    out = {"file": path, "mb_file": round(os.path.getsize(path) / 2**20, 2), "weights_mb": round(m.weight_bytes() / 2**20, 2),
           "kernel": m.kernel_name, "q4_layers": sum(L[n].q4 is not None for L in m.layers for n in L if hasattr(L[n], "q4")),
           "load_s": round(load_s, 2), "rss_after_load_mb": rss_load, "decode_tok_s": round(dec_tokens / dec_s, 2),
           "prefill_s_mean": round(pre_s / len(seqs), 4), "prefill_kernel": m.prefill_kernel,
           "act_q8": bool(act_q8), "decode_threads": threads}
    out["rss_after_generate_mb"] = _rss_mb()
    if ref:
        r = NumpyLM(ref, weights="fp32" if "fp32" in Path(ref).name else "int8", threads=1, kernel=kernel)
        agree = total = 0
        kl = []
        for ids in seqs:
            seq = list(ids)
            c = r.new_cache()
            lg = r.forward(seq, c)
            for _ in range(24):
                n = int(np.argmax(lg))
                seq.append(n)
                lg = r.forward([n], c)
            span = slice(len(ids) - 1, len(seq) - 1)
            a = np.asarray(r.forward(seq, r.new_cache(), all_positions=True))[span]
            if act_q8:
                # int8 activations are a decode-path kernel: score the logits decode actually produces
                c2 = m.new_cache()
                steps = [np.asarray(m.forward(list(ids), c2)).reshape(-1)]
                for n in seq[len(ids):-1]:
                    steps.append(np.asarray(m.forward([n], c2)).reshape(-1))
                b = np.stack(steps)
            else:
                b = np.asarray(m.forward(seq, m.new_cache(), all_positions=True))[span]
            agree += int((a.argmax(-1) == b.argmax(-1)).sum())
            total += a.shape[0]
            pa = np.exp(a - a.max(-1, keepdims=True)); pa /= pa.sum(-1, keepdims=True)
            lb = b - b.max(-1, keepdims=True); lb = lb - np.log(np.exp(lb).sum(-1, keepdims=True))
            la = np.log(pa + 1e-12)
            kl.extend((pa * (la - lb)).sum(-1).tolist())
        out |= {"top1_agreement_vs_ref": round(agree / total, 4), "positions": total, "mean_kl_vs_ref": round(float(np.mean(kl)), 4)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default=None, help="reference .npz (fp32 export of the same checkpoint)")
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--kernel", default="auto", choices=["auto", "native", "numpy"])
    ap.add_argument("--act-q8", action="store_true", help="decode with int8 activations (HGAI_ACT_Q8); agreement on the decode path")
    ap.add_argument("--decode-threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        print(json.dumps(child(a.files[0], a.ref, a.new_tokens, a.kernel, a.act_q8, a.decode_threads)))
        return
    rows = []
    for f in a.files:
        cmd = [sys.executable, __file__, f, "--child", "--new-tokens", str(a.new_tokens), "--kernel", a.kernel, "--out", "-"]
        if a.ref:
            cmd += ["--ref", a.ref]
        if a.act_q8:
            cmd += ["--act-q8"]
        if a.decode_threads > 1:
            cmd += ["--decode-threads", str(a.decode_threads)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            rows.append({"file": f, "error": r.stderr[-800:]})
        else:
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(json.dumps(rows[-1], ensure_ascii=False))
    res = {"machine": platform.machine(), "platform": platform.platform(), "python": platform.python_version(),
           "note": "per-machine numbers; not Raspberry Pi validation unless machine is the Pi", "rows": rows}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

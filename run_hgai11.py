#!/usr/bin/env python3
"""HGAI v11 command line.

  corpus     build the pretraining corpus (Korean Wikipedia dump + local text)
  tokenizer  train the SentencePiece tokenizer
  pack       tokenize the corpus into uint16 train/val bins
  sft-data   build chat SFT train/val JSONL
  pretrain   causal LM pretraining
  sft        chat fine-tuning from a pretrained checkpoint
  eval       evaluation report + human rubric CSV
  approve    allow generated replies for users after human review
  ask        answer a fixed diverse question set -> questions.md
  export     fp16 compact checkpoint for deployment
  export-npz PyTorch-free runtime file (int8 by default) for the Raspberry Pi
  bench      CPU speed benchmark (optionally int8; .npz uses the numpy backend)
  review     human review queue -> data/review/accepted.jsonl
  chat       talk to the model (--once for a single reply)
  serve      Unix-socket server, drop-in for the v10 `run_hgai.py --serve`
  healthcheck  ask a running server a few questions (exit 1 on failure)
  status     training result vs quality approval of a checkpoint

The v10 CLI (run_hgai.py) and its checkpoints are unchanged.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))


def cmd_corpus(a):
    from hgai11.corpus import dedupe, iter_wiki_dump, local_documents, text_files, write_corpus
    sources = []
    if a.wiki:
        wiki = iter_wiki_dump(a.wiki, max_docs=a.max_docs)
        if a.max_minutes:
            import time
            deadline = time.time() + a.max_minutes * 60
            wiki = itertools.takewhile(lambda _: time.time() < deadline, wiki)
        sources.append(dedupe(wiki))
    if a.text_dir:
        sources.append(dedupe(text_files(a.text_dir)))
    if not a.no_local:
        # Local reviewed text is small; repeat it so persona/facts are not drowned out.
        sources.extend(local_documents() for _ in range(a.local_repeat))
    print(json.dumps(write_corpus(itertools.chain(*sources), a.out), ensure_ascii=False))


def cmd_corpus_ml(a):
    from hgai11.mlcorpus import build_ml_corpus
    from hgai11.profiles import profile
    prof = profile(a.profile)
    budget = json.loads(a.lang_budget) if getattr(a, "lang_budget", None) else prof.get("lang_budget")
    stats = build_ml_corpus(a.out, wiki=a.wiki, max_wiki_docs=a.max_docs, pretrain_dirs=prof["pretrain_dirs"],
                            budget=budget, max_chars=a.max_chars, seed=a.seed,
                            budget_mode=getattr(a, "budget_mode", "cap"))
    print(json.dumps({k: v for k, v in stats.items() if k != "filter_by_source"}, ensure_ascii=False))


def cmd_tokenizer(a):
    from hgai11.corpus import read_corpus
    from hgai11.sft_data import read_jsonl
    from hgai11.tokenizer import train_tokenizer

    def sft_texts():
        if a.sft_dir:
            for r in read_jsonl(Path(a.sft_dir) / "train.jsonl"):
                yield "\n".join(m["content"] for m in r["messages"]) + ("\n" + r["context"] if r.get("context") else "")

    if a.balanced:
        from hgai11.mlcorpus import balanced_sentences

        def texts():
            yield from balanced_sentences(a.corpus, a.max_sentences)
            yield from sft_texts()
    else:
        def texts():
            yield from read_corpus(a.corpus)
            yield from sft_texts()
    path = train_tokenizer(texts(), a.out, vocab_size=a.vocab_size, max_sentences=a.max_sentences,
                           character_coverage=a.character_coverage)
    from hgai11.tokenizer import Tokenizer
    res = {"tokenizer": str(path), "vocab_size": Tokenizer(path).vocab_size,
           "character_coverage": a.character_coverage, "balanced": a.balanced}
    if a.balanced:
        from hgai11.mlcorpus import balanced_sentences
        res["sentences_by_lang"] = getattr(balanced_sentences, "last", None)
    print(json.dumps(res, ensure_ascii=False))


def cmd_pack(a):
    from hgai11.corpus import pack_tokens, read_corpus
    from hgai11.tokenizer import Tokenizer
    if a.langs:
        from hgai11.mlcorpus import read_corpus_records
        docs = read_corpus_records(a.corpus)
    else:
        docs = read_corpus(a.corpus)
    print(json.dumps(pack_tokens(Tokenizer(a.tokenizer), docs, a.out, a.val_every)))


def cmd_tokaudit(a):
    from hgai11 import tokaudit
    samples = tokaudit.samples_from_files(a.samples, per_lang=a.per_lang)
    rep = {}
    for t in a.tokenizer:
        r = tokaudit.audit(tokaudit.load_tokenizer(t), samples)
        r["verdict"] = tokaudit.verdict(r)
        rep[str(t)] = r
    out = {"samples": {k: len(v) for k, v in samples.items()}, "tokenizers": rep}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


def cmd_sft_data(a):
    from hgai11.sft_data import build_sft, write_jsonl, write_mix
    train, val, stats, info = build_sft(seed=a.seed, with_stats=True, profile=a.profile, v12=getattr(a, "v12", False))
    write_jsonl(train, Path(a.out) / "train.jsonl")
    write_jsonl(val, Path(a.out) / "val.jsonl")
    write_mix(a.out, info)
    print(json.dumps({"train": len(train), "val": len(val), "sources": stats, "mix": info["mix"],
                      "dropped_by_cap": info["dropped_by_cap"], "profile": a.profile,
                      "removed_eval_overlap": info["removed_eval_overlap"], "examples_by_lang": info["examples_by_lang"],
                      "after": {k: v for k, v in info["after"].items() if k != "top_sentences"}}, ensure_ascii=False))


def _train_args(a, mode):
    from hgai11.train import TrainArgs
    keys = TrainArgs.__dataclass_fields__
    return TrainArgs(mode=mode, **{k: v for k, v in vars(a).items() if k in keys and k != "mode"})


def cmd_pretrain(a):
    from hgai11.train import train
    print(json.dumps(train(_train_args(a, "pretrain"))))


def cmd_sft(a):
    from hgai11.train import train
    print(json.dumps(train(_train_args(a, "sft"))))


def cmd_eval(a):
    from hgai11.evaluate import run_eval
    rep = run_eval(a.checkpoint, a.sft_dir, a.out, int8=a.int8, seed=a.seed, neural=a.neural)
    print(json.dumps({k: v for k, v in rep.items() if k != "facts"} | {"facts": {k: v for k, v in rep["facts"].items() if k != "fails"}},
                     ensure_ascii=False, indent=2))


def cmd_eval_ml(a):
    from hgai11.evalml import run_eval_ml
    rep = run_eval_ml(a.checkpoint, a.out, heldout=a.heldout, baseline=a.baseline, npz_fp32=a.npz_fp32,
                      npz_int8=a.npz_int8, neural=a.neural, max_seconds=a.max_seconds,
                      max_new_tokens=a.max_new_tokens, seed=a.seed, threads=a.threads, skip_quant=a.skip_quant,
                      max_texts=a.max_texts)
    short = {k: rep[k] for k in ("perplexity", "ko_en_regression") if k in rep}
    short["dialogue_final"] = {l: v["final"] for l, v in rep["dialogue"].items()}
    short["regression_pass_rate"] = rep["regression"]["pass_rate"]
    if "quantization" in rep:
        short["quantization"] = {k: v for k, v in rep["quantization"].items() if k != "speed_memory"}
    print(json.dumps(short, ensure_ascii=False))


def cmd_approve(a):
    from hgai11.evaluate import approve
    print(json.dumps(approve(a.checkpoint, Path(a.report) / "eval_report.json", Path(a.report) / "human_rubric.csv",
                             by=a.by, min_naturalness=a.min_naturalness, min_logprob=a.min_logprob, force=a.force),
                     ensure_ascii=False, indent=2))


def cmd_ask(a):
    from hgai11.ask import run_questions
    print(json.dumps(run_questions(a.checkpoint, a.out, seed=a.seed), ensure_ascii=False))


def cmd_export(a):
    from hgai11.quantize import export_fp16
    print(json.dumps(export_fp16(a.checkpoint, a.out)))


def cmd_export_npz(a):
    from hgai11.npmodel import export_npz
    print(json.dumps(export_npz(a.checkpoint, a.out, quant=a.quant)))


def cmd_requant_int4(a):
    from hgai11.npmodel import requant_int4
    print(json.dumps(requant_int4(a.src, a.out)))


def cmd_bench(a):
    if str(a.checkpoint).endswith(".npz"):
        from hgai11.npmodel import benchmark as npbench
        res = {"numpy_" + w: npbench(a.checkpoint, weights=w, threads=a.threads) for w in ("fp32", "int8")}
        print(json.dumps(res, indent=2))
        return
    from hgai11.quantize import benchmark, quantize_int8
    from hgai11.train import load_checkpoint
    model, tok, _ = load_checkpoint(a.checkpoint)
    res = {"fp32": benchmark(model, tok, threads=a.threads)}
    if a.int8:
        res["int8"] = benchmark(quantize_int8(model), tok, threads=a.threads)
    print(json.dumps(res, indent=2))


def cmd_review(a):
    from hgai11.review import review
    print(json.dumps(review(a.queue)))


def _engine(a):
    from hgai11.engine import HGAIEngineV11
    return HGAIEngineV11(a.checkpoint, int8=a.int8, seed=a.seed, threads=a.threads, neural=a.neural,
                         backend=a.backend, v10_model=a.v10_model, max_seconds=a.max_seconds,
                         max_new_tokens=a.max_new_tokens, kernel=a.kernel, card_direct=not a.card_neural,
                         max_prompt_tokens=getattr(a, "max_prompt_tokens", 0),
                         continue_tokens=getattr(a, "continue_tokens", 48),
                         min_reply_tokens=getattr(a, "min_reply_tokens", 0), prefill_seconds=getattr(a, "prefill_seconds", 0.0),
                         trim_replies=getattr(a, "trim_replies", 0), system_style=getattr(a, "system_prompt", "full"),
                         keep_user_turns=getattr(a, "keep_user_turns", False))


def _no_torch_for_numpy(a):
    """Serving an .npz never needs PyTorch. An installed torch would still be imported
    by hgai_core (v10 compatibility) and cost ~200+ MB RSS and a minute of startup on a Pi."""
    if a.backend == "numpy" or (a.backend == "auto" and str(a.checkpoint).endswith(".npz")):
        if not a.v10_model:
            os.environ["HGAI_NO_TORCH"] = "1"


def cmd_serve(a):
    import signal
    import time
    t0 = time.monotonic()
    _no_torch_for_numpy(a)
    from hgai11.server import HGAIServer, peak_rss_mb, rss_mb
    if a.min_free_mb:
        free = _mem_available_mb()
        if free is not None and free < a.min_free_mb:
            sys.exit(f"not enough free memory: {free:.0f} MB < {a.min_free_mb} MB")
    eng = _engine(a)
    srv = HGAIServer(eng, a.socket, keep_alive=a.keep_alive, idle=a.idle, socket_mode=int(a.socket_mode, 8),
                     temperature=a.temperature, soft_memory_mb=a.soft_memory_mb,
                     log=lambda m: print(m, file=sys.stderr, flush=True), request_timeout=a.request_timeout,
                     session_ttl=a.session_ttl, max_sessions=a.max_sessions,
                     shared_default_session=a.shared_default_session)
    stopping = {}

    def on_term(signum, _frame):
        # systemd stops the service with SIGTERM and sends SIGKILL after TimeoutStopSec. Stop accepting at once,
        # log when the stop began, and make sure the process is gone within STOP_GRACE seconds even if the main
        # thread is held up (a Pi log showed a stop that ran into SIGKILL).
        if stopping:
            return
        stopping["t"] = time.monotonic()
        print(f"signal {signum}: stopping (requests in flight are cut)", file=sys.stderr, flush=True)
        srv.stop()
        import threading
        t = threading.Timer(STOP_GRACE, lambda: _hard_exit(f"still running {STOP_GRACE} s after signal {signum}", 1))
        t.daemon = True
        t.start()
    signal.signal(signal.SIGTERM, on_term)
    srv.stats["startup_s"] = round(time.monotonic() - t0, 2)
    print(f"loaded, rss {rss_mb():.0f} MB (peak {peak_rss_mb() or 0:.0f} MB) in {srv.stats['startup_s']} s; "
          f"kernel={eng.info().get('kernel')} torch_loaded={'torch' in sys.modules}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.stop()
    # The socket is closed and unlinked (serve_forever's finally). Skip interpreter finalization: freeing every
    # object of a model that the Pi may have partly swapped out, and waiting on connection threads, is what can
    # outlast systemd's stop timeout. Nothing is left to write.
    if stopping:
        _hard_exit(f"stopped in {time.monotonic() - stopping['t']:.2f} s", 0)


STOP_GRACE = 8.0


def _hard_exit(msg: str, code: int):
    print(msg, file=sys.stderr, flush=True)
    try:
        sys.stdout.flush()
    finally:
        os._exit(code)


def _mem_available_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None


def cmd_healthcheck(a):
    """Ask the running server a few questions. Fails on: no answer in time (reported
    as a timeout, not as an empty reply), an empty reply, a reply slower than its
    limit, RSS above --max-rss-mb, an expected substring missing (--expect Q=TEXT)."""
    import time
    from hgai11.server import request
    t0 = time.time()
    problems = []
    try:
        info = json.loads(request(a.socket, "", fmt="json", timeout=a.timeout, extra={"cmd": "info"},
                                  raise_on_timeout=True).decode())
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"no answer: {exc!r}"}))
        sys.exit(1)
    inf = info.get("info") or {}
    rss = inf.get("rss_mb")
    if a.max_rss_mb and rss and rss > a.max_rss_mb:
        problems.append(f"rss {rss:.0f} MB > {a.max_rss_mb}")
    if a.forbid_torch and inf.get("torch_loaded"):
        problems.append("torch is loaded in the server process")
    expect = dict(e.split("=", 1) for e in (a.expect or []))
    fast = a.question or ["안녕!", "Gunsaw 개발자는 누구야?", "12*12는?"]
    plan = [(q, a.fast_seconds or a.timeout) for q in fast] + [(q, a.timeout) for q in (a.open_question or [])]
    answers, timings = {}, {}
    for q, limit in plan:
        t = time.time()
        r = ""
        try:
            raw = request(a.socket, q, fmt=a.format, timeout=a.timeout, raise_on_timeout=True).decode("utf-8", "replace")
            r = raw.strip()
            if a.format in ("json", "json-line") and r:
                r = (json.loads(r).get("reply") or "").strip()
        except TimeoutError:
            problems.append(f"{q}: timeout (no reply within {a.timeout:g}s)")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{q}: {exc!r}")
        dt = time.time() - t
        timings[q] = round(dt, 3)
        if not r and not any(p.startswith(q + ":") for p in problems):
            problems.append(f"{q}: empty reply")
        if r and dt > limit:
            problems.append(f"{q}: slow ({dt:.1f}s > {limit:g}s)")
        if q in expect and expect[q] not in r:
            problems.append(f"{q}: expected {expect[q]!r}")
        answers[q] = r[:200]
    try:
        after = json.loads(request(a.socket, "", fmt="json", timeout=a.timeout, extra={"cmd": "info"}).decode())["info"]
        rss_after, peak = after.get("rss_mb"), after.get("peak_rss_mb")
        last = after.get("stats", {}).get("last", [])[-len(plan):]
    except Exception:  # noqa: BLE001
        rss_after = peak = None
        last = []
    if a.max_rss_mb and rss_after and rss_after > a.max_rss_mb:
        problems.append(f"rss after questions {rss_after:.0f} MB > {a.max_rss_mb}")
    probe = _context_probe(a, problems) if getattr(a, "context_probe_seconds", 0) else None
    out = {"ok": not problems, "problems": problems, "rss_mb": rss, "rss_after_mb": rss_after, "peak_rss_mb": peak,
           "seconds": round(time.time() - t0, 2), "timings": timings, "answers": answers, "routes": last,
           "kernel": inf.get("kernel"), "torch_loaded": inf.get("torch_loaded"),
           "startup_s": (inf.get("stats") or {}).get("startup_s"), "context_probe": probe}
    print(json.dumps(out, ensure_ascii=False))
    sys.exit(0 if not problems else 1)


CONTEXT_PROBE = [
    "내 고양이 이름은 보리야. 세 살이고 낮에는 창가에서 자고 저녁에는 장난감 쥐를 쫓아다녀. 간식은 닭가슴살을 제일 좋아해.",
    "오늘은 아침에 비가 와서 우산을 챙겼는데, 점심쯤 날이 개서 공원을 한 바퀴 걸었어. 벤치에 앉아서 책도 조금 읽었고.",
    "다음 주에는 친구랑 바닷가 마을로 여행을 가. 기차로 세 시간쯤 걸리고, 숙소는 바다가 보이는 작은 민박이야.",
    "아까 말한 내 고양이 이름이 뭐였지?",
]


def _context_probe(a, problems):
    """A long conversation in its own session (Raw, so the model handles every turn): the last prompt
    fills the serving window. Fails when a turn's first token comes later than --context-probe-seconds.
    The server's own timings (prefill, cached tokens, first token, total) are reported."""
    import time
    from hgai11.server import request
    sid = f"healthcheck-context-{int(time.time())}"
    turns = []
    for q in CONTEXT_PROBE:
        t = time.time()
        try:
            raw = request(a.socket, q, fmt="json", timeout=a.timeout, extra={"mode": "raw", "session": sid},
                          raise_on_timeout=True).decode("utf-8", "replace")
            r = (json.loads(raw).get("reply") or "").strip()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"context probe: {exc!r}")
            return {"turns": turns}
        turns.append({"seconds": round(time.time() - t, 2), "reply": r[:80]})
    try:
        info = json.loads(request(a.socket, "", fmt="json", timeout=a.timeout, extra={"cmd": "info"}).decode())["info"]
        last = [x for x in (info.get("stats") or {}).get("last", []) if x.get("mode") == "raw"][-len(CONTEXT_PROBE):]
        budget = (info.get("context_budget") or {})
    except Exception:  # noqa: BLE001
        last, budget = [], {}
    for t, item in zip(turns, last):
        perf = item.get("perf") or {}
        t.update({k: perf.get(k) for k in ("prompt_tokens", "cached_tokens", "prefill_s", "first_token_s", "new_tokens",
                                           "tokens_per_s", "total_s")})
        ft = perf.get("first_token_s")
        if ft is not None and ft > a.context_probe_seconds:
            problems.append(f"context probe: first token after {ft:.1f}s > {a.context_probe_seconds:g}s "
                            f"(prompt {perf.get('prompt_tokens')} tokens, {perf.get('cached_tokens')} cached)")
    return {"turns": turns, "budget": budget, "max_prompt_tokens_seen": max((t.get("prompt_tokens") or 0) for t in turns)}


def cmd_build_kernel(a):
    from hgai11.q8native import build
    r = build(a.out_dir)
    print(json.dumps(r, ensure_ascii=False))
    sys.exit(0 if r["ok"] or a.optional else 1)


def cmd_bench_np(a):
    """Speed and memory of the numpy runtime on this machine (no server, no PyTorch)."""
    import subprocess
    if len(a.modes) > 1:  # one process per mode: peak RSS must not mix modes
        for mode in a.modes:
            subprocess.run([sys.executable, __file__, "bench-np", "--checkpoint", a.checkpoint, "--modes", mode,
                            "--new-tokens", str(a.new_tokens), "--threads", str(a.threads)], check=False)
        return
    os.environ["HGAI_NO_TORCH"] = "1"
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(var, str(a.threads or 1))
    from hgai11.npmodel import benchmark
    weights, kernel = a.modes[0].split(":")
    try:
        r = benchmark(a.checkpoint, weights=weights, kernel=kernel, new_tokens=a.new_tokens, threads=a.threads)
    except RuntimeError as exc:
        r = {"weights": weights, "kernel": kernel, "error": str(exc)}
    print(json.dumps(r, ensure_ascii=False), flush=True)


def cmd_status(a):
    from hgai11.status import model_status
    print(json.dumps(model_status(a.checkpoint, a.report, a.out), ensure_ascii=False, indent=2))


def cmd_chat(a):
    eng = _engine(a)
    if a.once is not None:
        tr = {}
        print(eng.reply(a.once, temperature=a.temperature, trace=tr))
        if a.trace:
            print(json.dumps(tr), file=sys.stderr)
        return
    print("HGAI v11 대화 시작! 종료: exit")
    print(json.dumps(eng.info(), ensure_ascii=False))
    while True:
        try:
            q = input("너: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "종료"}:
            break
        tr = {}
        print("HGAI:", eng.reply(q, temperature=a.temperature, trace=tr), f"[{tr['route']}]" if a.trace else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("corpus")
    p.add_argument("--wiki", help="kowiki-*-pages-articles.xml.bz2")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=0.0, help="stop reading the dump after this long")
    p.add_argument("--text-dir")
    p.add_argument("--no-local", action="store_true")
    p.add_argument("--local-repeat", type=int, default=3)
    p.add_argument("--out", default="data/build/corpus.jsonl")
    p.set_defaults(fn=cmd_corpus)

    p = sub.add_parser("corpus-ml", help="multilingual pretraining corpus (pi-ml profile)")
    p.add_argument("--wiki", help="kowiki-*-pages-articles.xml.bz2")
    p.add_argument("--max-docs", type=int, default=None, help="Wikipedia documents to read")
    p.add_argument("--max-chars", type=int, default=0, help="total character budget (0 = all available text)")
    p.add_argument("--profile", default="pi-ml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/build_ml/corpus.jsonl")
    p.add_argument("--lang-budget", default=None,
                   help='JSON shares, e.g. {"ko":0.22,"en":0.20,...} (default: the profile\'s)')
    p.add_argument("--budget-mode", default="cap", choices=["cap", "exact"],
                   help="cap: shares are upper limits; exact: size the corpus so every language reaches its share")
    p.set_defaults(fn=cmd_corpus_ml)

    p = sub.add_parser("tokaudit", help="tokenizer coverage / compression / byte fallback per language")
    p.add_argument("--tokenizer", nargs="+", required=True, help=".model, .pt or .npz")
    p.add_argument("--samples", nargs="+", default=["data/ml"], help="JSONL files or directories")
    p.add_argument("--per-lang", type=int, default=300)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_tokaudit)

    p = sub.add_parser("tokenizer")
    p.add_argument("--corpus", default="data/build/corpus.jsonl")
    p.add_argument("--sft-dir", default="data/build/sft")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--max-sentences", type=int, default=2_000_000)
    p.add_argument("--character-coverage", type=float, default=0.9995)
    p.add_argument("--balanced", action="store_true", help="flatten language shares (corpus with a lang field)")
    p.add_argument("--out", default="data/build/hgai11_spm")
    p.set_defaults(fn=cmd_tokenizer)

    p = sub.add_parser("pack")
    p.add_argument("--corpus", default="data/build/corpus.jsonl")
    p.add_argument("--tokenizer", default="data/build/hgai11_spm.model")
    p.add_argument("--out", default="data/build/pretrain")
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--langs", action="store_true", help="corpus has a lang field: per-language token counts")
    p.set_defaults(fn=cmd_pack)

    p = sub.add_parser("sft-data")
    p.add_argument("--out", default="data/build/sft")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", default="pi", choices=["pi", "pi-ml"])
    p.add_argument("--v12", action="store_true", help="pi-ml: add the checked V12 skill dialogues (hgai11/gen/v12.py)")
    p.set_defaults(fn=cmd_sft_data)

    for name, fn, defaults in (("pretrain", cmd_pretrain, dict(data="data/build/pretrain", out="checkpoints/hgai11_pretrain.pt", lr=6e-4, batch_size=16)),
                               ("sft", cmd_sft, dict(data="data/build/sft", out="checkpoints/hgai11_sft.pt", lr=2e-4, batch_size=16))):
        p = sub.add_parser(name)
        p.add_argument("--data", default=defaults["data"])
        p.add_argument("--out", default=defaults["out"])
        p.add_argument("--tokenizer", default="data/build/hgai11_spm.model")
        p.add_argument("--preset", default="pi", choices=["tiny", "pi", "base"])
        p.add_argument("--init", default=None)
        p.add_argument("--resume", action="store_true")
        p.add_argument("--steps", type=int, default=2000)
        p.add_argument("--batch-size", type=int, default=defaults["batch_size"])
        p.add_argument("--grad-accum", type=int, default=1)
        p.add_argument("--block-size", type=int, default=None)
        p.add_argument("--lr", type=float, default=defaults["lr"])
        p.add_argument("--warmup", type=int, default=100)
        p.add_argument("--dropout", type=float, default=0.0 if name == "pretrain" else 0.1)
        p.add_argument("--eval-every", type=int, default=200)
        p.add_argument("--eval-batches", type=int, default=20)
        p.add_argument("--seed", type=int, default=1337)
        p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--max-minutes", type=float, default=0.0)
        p.add_argument("--time-schedule", action="store_true",
                       help="run for --max-minutes with the cosine LR plan spread over that time")
        p.add_argument("--log", default=None)
        p.add_argument("--save-every-minutes", type=float, default=0.0,
                       help="write the resumable .last.pt at least this often (0 = only at evals)")
        p.add_argument("--keep-every", type=int, default=0, help="keep a weights-only .stepN.pt snapshot every N steps")
        p.add_argument("--max-epochs", type=float, default=0.0,
                       help="SFT: limit expected repeats per example (by unique examples and tokens); 0 = off")
        p.add_argument("--cpu-amp", default="off", choices=["off", "auto", "bf16"],
                       help="CPU training: bf16 autocast (auto = only where the CPU has native bf16)")
        p.add_argument("--profile", default=None, choices=["pi", "pi-ml"],
                       help="refuse a tokenizer/checkpoint/data of another profile (always checked against the data)")
        p.set_defaults(fn=fn)

    p = sub.add_parser("eval")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--sft-dir", default="data/build/sft")
    p.add_argument("--out", default="reports/v11")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--neural", default="on", choices=["on", "auto", "off"],
                   help="on: measure the model itself; auto: measure what users get")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("eval-ml", help="per-language perplexity, dialogue quality, ko/en regression, fp32 vs int8")
    p.add_argument("--checkpoint", required=True, help=".pt or .npz")
    p.add_argument("--out", default="reports/v11_ml")
    p.add_argument("--heldout", nargs="*", default=[], help="JSONL with held-out text ({text,lang} or SFT val)")
    p.add_argument("--baseline", default=None, help="ko/en baseline checkpoint, e.g. the v11 run 2 model")
    p.add_argument("--npz-fp32", default=None)
    p.add_argument("--npz-int8", default=None)
    p.add_argument("--skip-quant", action="store_true")
    p.add_argument("--neural", default="on", choices=["on", "auto", "off"])
    p.add_argument("--max-seconds", type=float, default=12.0, help="Pi reply time budget kept during evaluation")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--max-texts", type=int, default=60)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(fn=cmd_eval_ml)

    p = sub.add_parser("approve")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--report", default="reports/v11", help="directory with eval_report.json and scored human_rubric.csv")
    p.add_argument("--by", required=True, help="reviewer name")
    p.add_argument("--min-naturalness", type=float, default=3.5)
    p.add_argument("--min-logprob", type=float, default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("ask")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--out", default="reports/v11")
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("export")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--out", default="checkpoints/hgai11_fp16.pt")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("export-npz")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--out", default="checkpoints/hgai11_int8.npz")
    p.add_argument("--quant", default="int8", choices=["int8", "int4", "fp16", "fp32"])
    p.set_defaults(fn=cmd_export_npz)

    p = sub.add_parser("requant-int4", help="INT8 .npz -> INT4 .npz with numpy only (no PyTorch; for the Pi)")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_requant_int4)

    p = sub.add_parser("bench")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("review")
    p.add_argument("queue")
    p.set_defaults(fn=cmd_review)

    def engine_args(p):
        p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt", help=".pt (PyTorch) or .npz (numpy, no PyTorch)")
        p.add_argument("--backend", default="auto", choices=["auto", "torch", "numpy"])
        p.add_argument("--int8", action="store_true", help="int8 weights in memory (torch: dynamic quantization)")
        p.add_argument("--temperature", type=float, default=0.7)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--neural", default="auto", choices=["auto", "on", "off"],
                       help="auto: generated replies only for approved checkpoints")
        p.add_argument("--v10-model", default=None, help="v10 checkpoint for the fallback engine (optional)")
        p.add_argument("--max-seconds", type=float, default=0.0,
                       help="time budget for neural generation per reply; over budget -> v10 answers (0 = none)")
        p.add_argument("--max-new-tokens", type=int, default=120)
        p.add_argument("--kernel", default="auto", choices=["auto", "native", "numpy"],
                       help="int8 matmul: native C kernel (run_hgai11.py build-kernel) or numpy")
        p.add_argument("--card-neural", action="store_true",
                       help="let the model paraphrase reviewed cards (default: answer them as written)")
        p.add_argument("--max-prompt-tokens", type=int, default=0,
                       help="cut system+history+question to this many tokens, oldest turns first (0 = context window)")
        p.add_argument("--continue-tokens", type=int, default=48,
                       help="extra tokens a reply cut mid-sentence by --max-new-tokens may use to finish it")
        p.add_argument("--min-reply-tokens", type=int, default=0,
                       help="dynamic budget: the prompt may use the 512-token window up to this reserve for the reply "
                            "(the reply gets what is left, up to --max-new-tokens); 0 = prompt <= 512 - max-new-tokens")
        p.add_argument("--prefill-seconds", type=float, default=0.0,
                       help="shorten the prompt (oldest turns first) when its uncached part would take longer than this "
                            "to process at the speed measured on this device (0 = off)")
        p.add_argument("--trim-replies", type=int, default=0,
                       help="cut earlier assistant replies to this many tokens before dropping whole turns (0 = off)")
        p.add_argument("--keep-user-turns", action="store_true",
                       help="a reply kept out of the context keeps the user's turn (joined to their next message)")
        p.add_argument("--system-prompt", choices=["full", "compact"], default="full",
                       help="compact: the shorter system prompts of langs.SYSTEM_COMPACT")

    p = sub.add_parser("chat")
    engine_args(p)
    p.add_argument("--once")
    p.add_argument("--trace", action="store_true")
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("serve")
    engine_args(p)
    p.add_argument("--socket", default=os.environ.get("HGAIM_SOCKET", "/tmp/hgaim.sock"))
    p.add_argument("--socket-mode", default="660", help="octal permissions of the socket file")
    p.add_argument("--keep-alive", action="store_true", help="several newline-delimited requests per connection")
    p.add_argument("--idle", type=float, default=0.3, help="seconds of silence that end a request without newline")
    p.add_argument("--soft-memory-mb", type=float, default=0, help="clear stored conversations above this RSS")
    p.add_argument("--min-free-mb", type=float, default=0, help="refuse to start with less available memory")
    p.add_argument("--request-timeout", type=float, default=0.0,
                   help="seconds from request to reply, queue wait included (0 = unbounded)")
    p.add_argument("--session-ttl", type=float, default=1800.0,
                   help="forget a conversation after this many idle seconds (memory only, never on disk)")
    p.add_argument("--max-sessions", type=int, default=64, help="conversations kept at once (least recent dropped)")
    p.add_argument("--shared-default-session", action="store_true",
                   help="old behaviour: requests without a session key share one history (leaks between users)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("build-kernel", help="compile the optional native int8 kernel for this machine")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--optional", action="store_true", help="exit 0 even if no compiler is available")
    p.set_defaults(fn=cmd_build_kernel)

    p = sub.add_parser("bench-np", help="numpy runtime speed/memory per mode, one process each")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--modes", nargs="+", default=["int8:native", "int8:numpy", "fp32:numpy"])
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p.set_defaults(fn=cmd_bench_np)

    p = sub.add_parser("healthcheck")
    p.add_argument("--socket", default=os.environ.get("HGAIM_SOCKET", "/tmp/hgaim.sock"))
    p.add_argument("--format", default="plain", choices=["plain", "line", "json", "json-line", "length"])
    p.add_argument("--question", action="append")
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--max-rss-mb", type=float, default=0)
    p.add_argument("--fast-seconds", type=float, default=0, help="limit for the default/--question replies")
    p.add_argument("--context-probe-seconds", type=float, default=0,
                   help="also run a 4-turn Raw conversation that fills the prompt window; fail when a first token "
                        "comes later than this (0 = no probe)")
    p.add_argument("--open-question", action="append", help="open-ended question: must answer within --timeout")
    p.add_argument("--expect", action="append", help="QUESTION=TEXT the reply must contain")
    p.add_argument("--forbid-torch", action="store_true", help="fail if the server imported PyTorch")
    p.set_defaults(fn=cmd_healthcheck)

    p = sub.add_parser("status")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--report", default=None, help="directory with eval_report.json (optional)")
    p.add_argument("--out", default=None, help="write the status JSON here")
    p.set_defaults(fn=cmd_status)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

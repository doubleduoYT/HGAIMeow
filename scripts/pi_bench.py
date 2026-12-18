"""Runtime benchmark for the Raspberry Pi: decode threads x decode kernel, memory, heat, neighbours.

    python3 scripts/pi_bench.py --out bench.json model.npz [other.npz ...]
        [--threads 1,2,3,4] [--act 0,1] [--prompt-tokens 96] [--new-tokens 48]
        [--probe-url http://127.0.0.1:8080/health] [--max-temp 78]

Each configuration runs in its own child process (memory of one never counts for another) and
reports: RSS after load and peak RSS (VmHWM), prompt and decode speed, first-token latency, CPU
seconds per generated token, and a hash of the greedy tokens (float decode on any thread count
must give the same tokens; integer decode may differ and is compared against fp32 separately by
scripts/quant_study.py --act-q8).

Effect on other services: while every configuration runs, a probe process at normal priority does
a fixed amount of work in a loop and sleeps 5 ms between rounds. Its round time (CPU share it
still gets) and its oversleep (scheduling delay) are compared with the same probe on an idle
system, measured first. With --probe-url the probe also times an HTTP GET to a local service of
your choice (the website, a bot's health endpoint); nothing is sent to the HGAIM socket.

Safety: the benchmark itself runs at nice 10, starts a configuration only when MemAvailable is
above file size + 200 MB, waits (up to 90 s) for the SoC to cool below --max-temp before each
configuration and skips it if it does not, and records the firmware throttle flags. It does not
stop, restart or reconfigure any service and needs no PyTorch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mem_available_mb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def soc_temp() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def throttled() -> str | None:
    try:
        r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip().split("=")[-1] or None
    except (OSError, subprocess.SubprocessError):
        return None


def _status(key: str) -> float:
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024
    return float("nan")


# ------------------------------------------------------------------ child: one configuration
def child(path: str, threads: int, act: int, prompt_tokens: int, new_tokens: int, repeats: int) -> dict:
    os.environ["HGAI_DECODE_THREADS"] = str(threads)
    os.environ["HGAI_ACT_Q8"] = "1" if act else ""
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from hgai11.npmodel import NumpyLM
    try:
        os.nice(10)
    except OSError:
        pass
    t0 = time.perf_counter()
    m = NumpyLM(path, weights="int8", threads=threads, kernel="auto")
    load_s = time.perf_counter() - t0
    kernel = m.kernel
    used_threads = kernel.threads if kernel is not None else 1
    used_act = bool(kernel is not None and getattr(kernel, "act_q8", False))
    rss_load = _status("VmRSS:")
    rng = np.random.default_rng(0)
    vocab = m.cfg.vocab_size
    prompt = [int(t) for t in rng.integers(5, min(vocab, 30000) - 1, prompt_tokens)]
    pre, first, dec, cpu, toks = [], [], [], [], []
    for _ in range(repeats):
        cache = m.new_cache()
        c0 = os.times()
        t = time.perf_counter()
        logits = m.forward(prompt, cache)
        pre.append(time.perf_counter() - t)
        out = []
        t = time.perf_counter()
        for i in range(new_tokens):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            logits = m.forward([nxt], cache)
            if i == 0:
                first.append(pre[-1] + time.perf_counter() - t)
        dec.append(time.perf_counter() - t)
        c1 = os.times()
        cpu.append((c1.user - c0.user) + (c1.system - c0.system))
        toks.append(out)
    return {"file": path, "threads_requested": threads, "threads": used_threads, "act_q8": used_act,
            "kernel": "native" if kernel is not None else "numpy", "load_s": round(load_s, 2),
            "rss_after_load_mb": round(rss_load, 1), "rss_peak_mb": round(_status("VmHWM:"), 1),
            "prefill_tok_s": round(prompt_tokens / statistics.median(pre), 1),
            "first_token_s": round(statistics.median(first), 3),
            "decode_tok_s": round(new_tokens / statistics.median(dec), 2),
            "cpu_s_per_token": round(statistics.median(cpu) / (prompt_tokens + new_tokens), 4),
            "tokens_sha": hashlib.sha256(json.dumps(toks[0]).encode()).hexdigest()[:12],
            "same_tokens_each_repeat": all(t == toks[0] for t in toks)}


# ------------------------------------------------------------------ probe: the "other services"
def probe(stop_file: str, out_file: str, url: str | None) -> None:
    work = b"x" * (64 * 1024)
    rounds, oversleep, http = [], [], []
    last_http = 0.0
    while not os.path.exists(stop_file):
        t = time.perf_counter()
        h = work
        for _ in range(40):
            h = hashlib.sha256(h).digest() * 2048
        rounds.append(time.perf_counter() - t)
        t = time.perf_counter()
        time.sleep(0.005)
        oversleep.append(time.perf_counter() - t - 0.005)
        if url and time.perf_counter() - last_http > 0.5:
            import urllib.request
            last_http = time.perf_counter()
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    r.read(65536)
                http.append(time.perf_counter() - last_http)
            except Exception:
                http.append(None)
    Path(out_file).write_text(json.dumps({"rounds": rounds, "oversleep": oversleep, "http": http}))


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summarize_probe(d: dict) -> dict:
    http = d.get("http") or []
    out = {"rounds": len(d["rounds"]), "work_ms_p50": round(1000 * statistics.median(d["rounds"]), 2) if d["rounds"] else None,
           "work_ms_p95": round(1000 * _pct(d["rounds"], 0.95), 2) if d["rounds"] else None,
           "oversleep_ms_p95": round(1000 * _pct(d["oversleep"], 0.95), 2) if d["oversleep"] else None,
           "oversleep_ms_max": round(1000 * max(d["oversleep"]), 2) if d["oversleep"] else None}
    if http:
        ok = [h for h in http if h is not None]
        out |= {"http_requests": len(http), "http_failed": len(http) - len(ok),
                "http_ms_p50": round(1000 * statistics.median(ok), 1) if ok else None,
                "http_ms_p95": round(1000 * _pct(ok, 0.95), 1) if ok else None}
    return out


def run_with_probe(cmd: list[str] | None, url: str | None, idle_seconds: float, tmp: Path) -> tuple[dict | None, dict]:
    stop, pout = tmp / "probe.stop", tmp / "probe.json"
    stop.unlink(missing_ok=True)
    pout.unlink(missing_ok=True)
    p = subprocess.Popen([sys.executable, __file__, "--probe", str(stop), str(pout)] + (["--probe-url", url] if url else []))
    result = None
    try:
        if cmd is None:
            time.sleep(idle_seconds)
        else:
            r = subprocess.run(cmd, capture_output=True, text=True)
            result = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-600:]}
    finally:
        stop.write_text("1")
        p.wait(timeout=30)
    return result, summarize_probe(json.loads(pout.read_text()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--threads", default="1,2,3,4")
    ap.add_argument("--act", default="0,1", help="0: float decode (current service), 1: integer decode (HGAI_ACT_Q8)")
    ap.add_argument("--prompt-tokens", type=int, default=96)
    ap.add_argument("--new-tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--probe-url", default=None)
    ap.add_argument("--max-temp", type=float, default=78.0)
    ap.add_argument("--idle-seconds", type=float, default=6.0)
    ap.add_argument("--child", nargs=3, metavar=("FILE", "THREADS", "ACT"), help=argparse.SUPPRESS)
    ap.add_argument("--probe", nargs=2, metavar=("STOP", "OUT"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.probe:
        probe(a.probe[0], a.probe[1], a.probe_url)
        return
    if a.child:
        print(json.dumps(child(a.child[0], int(a.child[1]), int(a.child[2]), a.prompt_tokens, a.new_tokens, a.repeats)))
        return
    if not a.files or not a.out:
        ap.error("give model files and --out")
    tmp = Path(a.out).with_suffix(".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    res = {"machine": platform.machine(), "platform": platform.platform(), "python": platform.python_version(),
           "cpu_count": os.cpu_count(), "model": (Path("/proc/device-tree/model").read_text(errors="ignore").strip("\0")
                                                 if Path("/proc/device-tree/model").exists() else None),
           "note": "numbers are for this machine only", "rows": []}
    _, res["probe_idle"] = run_with_probe(None, a.probe_url, a.idle_seconds, tmp)
    res["start"] = {"mem_available_mb": round(mem_available_mb(), 1), "temp_c": soc_temp(), "throttled": throttled()}
    print("idle probe:", json.dumps(res["probe_idle"]))
    for f in a.files:
        for act in [int(x) for x in a.act.split(",")]:
            for th in [int(x) for x in a.threads.split(",")]:
                need = os.path.getsize(f) / 2**20 + 200
                row = {"file": f, "threads_requested": th, "act_q8_requested": bool(act)}
                if mem_available_mb() < need:
                    row["skipped"] = f"MemAvailable {mem_available_mb():.0f} MB < {need:.0f} MB"
                    res["rows"].append(row)
                    print(json.dumps(row))
                    continue
                waited = 0
                while (soc_temp() or 0) >= a.max_temp and waited < 90:
                    time.sleep(5)
                    waited += 5
                if (soc_temp() or 0) >= a.max_temp:
                    row["skipped"] = f"SoC {soc_temp()} C >= {a.max_temp} C after 90 s"
                    res["rows"].append(row)
                    print(json.dumps(row))
                    continue
                before = {"temp_c": soc_temp(), "mem_available_mb": round(mem_available_mb(), 1)}
                cmd = [sys.executable, __file__, "--child", f, str(th), str(act), "--prompt-tokens", str(a.prompt_tokens),
                       "--new-tokens", str(a.new_tokens), "--repeats", str(a.repeats)]
                r, pr = run_with_probe(cmd, a.probe_url, 0, tmp)
                row |= r or {}
                row |= {"before": before, "after": {"temp_c": soc_temp(), "throttled": throttled(),
                                                    "mem_available_mb": round(mem_available_mb(), 1)},
                        "probe": pr}
                if res["probe_idle"].get("work_ms_p50") and pr.get("work_ms_p50"):
                    row["probe_slowdown"] = round(pr["work_ms_p50"] / res["probe_idle"]["work_ms_p50"], 2)
                res["rows"].append(row)
                print(json.dumps({k: row.get(k) for k in ("file", "threads", "act_q8", "rss_peak_mb", "prefill_tok_s",
                                                          "decode_tok_s", "cpu_s_per_token", "tokens_sha", "probe_slowdown", "error")}))
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    print_table(res)


def print_table(res: dict) -> None:
    print("\n| file | decode | threads | RSS peak MB | prefill tok/s | decode tok/s | first token s | CPU s/token | "
          "other service: CPU slowdown | sched delay p95 ms | SoC C after | tokens |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["rows"]:
        if r.get("skipped") or r.get("error"):
            print(f"| {Path(r['file']).name} | {'int' if r.get('act_q8_requested') else 'float'} | {r['threads_requested']} | "
                  f"{r.get('skipped') or r.get('error', '')[:60]} |")
            continue
        p = r.get("probe", {})
        print(f"| {Path(r['file']).name} | {'integer' if r['act_q8'] else 'float'} | {r['threads']} | {r['rss_peak_mb']} | "
              f"{r['prefill_tok_s']} | {r['decode_tok_s']} | {r['first_token_s']} | {r['cpu_s_per_token']} | "
              f"x{r.get('probe_slowdown')} | {p.get('oversleep_ms_p95')} | {r['after']['temp_c']} | {r['tokens_sha']} |")


if __name__ == "__main__":
    main()

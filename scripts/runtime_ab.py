"""Runtime-only A/B: the same model weights served by two runtime versions.

  # 1. the items, from this (current) tree
  python scripts/runtime_ab.py items --sets answers,web,skills,persona,inputs --out items.json
  # 2. replies, once per runtime tree (the old tree is a `git worktree` of the released commit)
  python scripts/runtime_ab.py gen --root OLD_TREE --checkpoint m.npz --items items.json --modes guarded,hybrid --out old.jsonl
  python scripts/runtime_ab.py gen --root .        --checkpoint m.npz --items items.json --modes guarded,hybrid --out new.jsonl
  # 3. score both with the current scorer and compare
  python scripts/runtime_ab.py compare --items items.json --a old.jsonl --b new.jsonl --out ab.json

`gen` imports the engine from --root only, so each reply comes from that runtime's code;
scoring always uses the current scorer, so a difference is the runtime, not the ruler.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def cmd_items(a):
    sys.path.insert(0, str(HERE))
    from hgai11.evalsets import answer_eval, holdout_eval, input_eval_items, persona_eval_items, skills_eval_items, web_eval
    items = []
    for name in a.sets.split(","):
        items += {"answers": answer_eval, "web": web_eval, "skills": skills_eval_items,
                  "persona": persona_eval_items, "inputs": input_eval_items, "holdout": holdout_eval}[name]()
    Path(a.out).write_text(json.dumps(items, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(items), "items", file=sys.stderr)


def cmd_gen(a):
    root = Path(a.root).resolve()
    sys.path.insert(0, str(root))
    os.environ.setdefault("HGAI_NO_TORCH", "1")
    from hgai11.engine import HGAIEngineV11
    assert Path(sys.modules["hgai11.engine"].__file__).resolve().is_relative_to(root), "engine not from --root"
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        items = items[k::n]
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=a.seed,
                        max_seconds=60, max_new_tokens=256, max_prompt_tokens=192)
    with open(a.out, "w", encoding="utf-8") as f:
        for mode in a.modes.split(","):
            for it in items:
                eng.reset()
                eng.rng.seed(a.seed)
                tr = {}
                t = time.monotonic()
                reply = eng.reply(it["prompt"], trace=tr, mode=mode, deadline=time.monotonic() + 90)
                f.write(json.dumps({"id": it["id"], "mode": mode, "reply": reply, "seconds": round(time.monotonic() - t, 3),
                                    "trace": {k: tr.get(k) for k in ("source", "route", "finish_reason", "output_mode")}},
                                   ensure_ascii=False) + "\n")
                f.flush()


def _load(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            key = (r["mode"], r["id"])
            if key in out:
                raise ValueError(f"duplicate response {key}")
            out[key] = r
    return out


def cmd_compare(a):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "scripts"))
    from eval_v12 import score_row, summarize
    from hgai11.persona import persona_summary
    from hgai11.outputmode import exact_kind
    from hgai11.evalml import cat_marked
    items = {it["id"]: it for it in json.loads(Path(a.items).read_text(encoding="utf-8"))}
    A, B = _load(a.a), _load(a.b)
    expected = {(mode, i) for mode in {m for m, _ in A} for i in items}
    if not expected or A.keys() != expected or B.keys() != expected:
        raise ValueError("Incomplete or mismatched runtime responses")
    report = {"a": a.a, "b": a.b, "modes": {}}
    for mode in sorted({m for m, _ in A} & {m for m, _ in B}):
        keys = sorted(k for k in A if k[0] == mode and k in B)
        side = {}
        for name, src in (("a", A), ("b", B)):
            rows = [score_row(items[i], src[(mode, i)]["reply"], src[(mode, i)]["trace"], src[(mode, i)]["seconds"])
                    for _, i in keys]
            exact = [r for r in rows if exact_kind(r["prompt"])]
            side[name] = {"summary": summarize(rows) | {"persona": persona_summary(rows, items)},
                          "fffd": sum("\ufffd" in r["reply"] for r in rows),
                          "exact_requests": len(exact),
                          "exact_with_cat_style": sum(cat_marked(r["reply"], r["lang"]) for r in exact),
                          "rows": {r["id"]: r for r in rows}}
        ra, rb = side["a"]["rows"], side["b"]["rows"]
        same = sum(ra[i]["reply"] == rb[i]["reply"] for i in ra)
        flips = Counter()
        changed = []
        for i in ra:
            sa, sb = ra[i]["strict"], rb[i]["strict"]
            if sa is not None and sa != sb:
                flips["gained" if sb else "lost"] += 1
            if ra[i]["reply"] != rb[i]["reply"] and len(changed) < a.examples:
                changed.append({"id": i, "lang": ra[i]["lang"], "prompt": ra[i]["prompt"], "a": ra[i]["reply"], "b": rb[i]["reply"],
                                "strict_a": sa, "strict_b": sb})
        report["modes"][mode] = {"n": len(keys), "identical_replies": same, "strict_flips": dict(flips),
                                 "examples": changed,
                                 **{n: {k: v for k, v in side[n].items() if k != "rows"} for n in ("a", "b")}}
        sa, sb = side["a"]["summary"]["all"], side["b"]["summary"]["all"]
        print(f"{mode}: n {len(keys)} identical {same} | strict {sa['strict']} -> {sb['strict']} | lang_ok {sa['lang_ok']} -> {sb['lang_ok']}"
              f" | fffd {side['a']['fffd']} -> {side['b']['fffd']} | exact+cat {side['a']['exact_with_cat_style']} -> "
              f"{side['b']['exact_with_cat_style']} / {side['b']['exact_requests']} | flips {dict(flips)}", file=sys.stderr)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("--sets", default="answers,web,skills,persona,inputs")
    p.add_argument("--out", required=True)
    p = sub.add_parser("gen")
    p.add_argument("--root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--modes", default="raw,guarded,hybrid")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", default=None, help="k/n: every n-th item from k")
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--items", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--examples", type=int, default=40)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"items": cmd_items, "gen": cmd_gen, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()

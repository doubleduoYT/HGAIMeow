#!/usr/bin/env python3
"""REL-10 evaluation: the tone that fits the situation, 8 languages (data/eval_release/rel10_v1.jsonl),
and the REL-9 dialogues with the same replies format.

    python scripts/eval_rel10.py generate --checkpoint m.npz --mode raw --out replies.json   # any runtime
    python scripts/eval_rel10.py judge replies.json --out rel10.json                         # always HEAD
    python scripts/eval_rel10.py table DIR --out rel10_table.json                            # model x mode x runtime

Generating and judging are separate, so replies made by an older runtime (another commit's hgai11/,
.github/workflows/eval_models.yml) are scored with the same rules. That separates the two gains:
the same model on two runtimes is the runtime's gain; two models on one runtime is the model's.
Every reply is kept. The rates are form and keyword checks: read the replies before trusting one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETS = {"rel9": ROOT / "data" / "eval_release" / "rel9_v1.jsonl", "rel10": ROOT / "data" / "eval_release" / "rel10_v1.jsonl",
        "rel11": ROOT / "data" / "eval_release" / "rel11_v1.jsonl", "rel12": ROOT / "data" / "eval_release" / "rel12_v1.jsonl",
        "rel13": ROOT / "data" / "eval_release" / "rel13_v1.jsonl", "rel14": ROOT / "data" / "eval_release" / "rel14_v1.jsonl",
        "rel15": ROOT / "data" / "eval_release" / "rel15_v1.jsonl", "hgsoft": ROOT / "data" / "eval_release" / "hgsoft_kb_v1.jsonl"}
TONE_SETS = ("rel10", "rel11", "rel12", "rel13", "rel14", "rel15")   # judged by judge10
NO_LANG = ("translate", "code", "code_exec", "format", "fact")   # the reply's language is not the user's, or there is no prose
CLEAN = ("code", "translate", "formal", "rewrite")


def generate(a) -> int:
    os.environ.setdefault("HGAI_NO_TORCH", "1")
    from hgai11.engine import HGAIEngineV11
    eng = HGAIEngineV11(a.checkpoint, int8=True, neural="on", backend="numpy", threads=1, seed=0,
                        max_seconds=60, max_new_tokens=160,
                        max_prompt_tokens=int(os.environ.get("HGAI_EVAL_MAX_PROMPT", "192")),   # the Pi served with 192 up to RT2.1
                        min_reply_tokens=int(os.environ.get("HGAI_EVAL_MIN_REPLY", "0")),
                        trim_replies=int(os.environ.get("HGAI_EVAL_TRIM_REPLIES", "0")),
                        system_style=os.environ.get("HGAI_EVAL_SYSTEM", "full"),
                        keep_user_turns=os.environ.get("HGAI_EVAL_KEEP_USER", "0") == "1")
    eng.calc_rules, eng.tool_calls = a.calc_rules, a.tool_calls == "on"   # separate the rule calculator from tool use
    out = {"max_prompt_tokens": int(os.environ.get("HGAI_EVAL_MAX_PROMPT", "192")),
           "context_budget": {"min_reply_tokens": eng.min_reply_tokens, "trim_replies": eng.trim_replies, "system_style": eng.system_style,
                              "keep_user_turns": eng.keep_user_turns},
           "calc_rules": a.calc_rules, "tool_calls": a.tool_calls, "mode": a.mode, "seeds": a.seeds, "meta": eng.meta, "label": a.label, "runtime": a.runtime, "sets": {}}
    for name in a.sets.split(","):
        rows = out["sets"][name] = []
        for seed in range(a.seeds):
            for line in SETS[name].open(encoding="utf-8"):
                sc = json.loads(line)
                eng.reset()
                eng.rng.seed(seed)
                replies, src, sec, tools, details = [], [], 0.0, [], []
                visible = None
                for t in sc["turns"]:
                    tr, t0 = {}, time.monotonic()
                    eng.last_prompt = None
                    replies.append(eng.reply(t, trace=tr, mode=a.mode, deadline=t0 + 60))
                    sec = max(sec, time.monotonic() - t0)
                    src.append(tr.get("source"))
                    tools.append(tr.get("tool_calls") or [])   # Hybrid's <calc> calls (hgai11/tools.py), run or not
                    details.append(tr.get("detail"))
                if sc.get("kind") == "copy" and getattr(eng, "last_prompt", None):
                    # was the asked value still in the prompt of the last turn? (None: no model prompt, e.g. a rule)
                    seen = eng.tok.decode([int(i) for i in eng.last_prompt])
                    visible = all(re.search(x, seen) for x in sc["need"])
                lb = getattr(eng, "last_budget", None) or {}
                rows.append({"id": sc["id"], "seed": seed, "replies": replies, "source": src, "seconds": round(sec, 2), "tools": tools,
                             "prompt_tokens": lb.get("prompt_tokens"),
                             "details": details, "visible": visible, "max_prompt_tokens": eng.max_prompt_tokens})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def markers(text: str, lang: str) -> int:
    from hgai11.persona import nyang_count, profile
    body = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
    return max(profile(body, lang)["total"], nyang_count(body) if lang == "ko" else 0)


def tone_ok(want: str, n: int, text: str, lang: str) -> bool | None:
    from hgai11.persona import excessive, profile
    if want == "any":
        return None
    if want == "no":
        return n == 0 and bool(text.strip())
    if want == "light":
        return n <= 1
    return n > 0 and not excessive(profile(text, lang), text)


def run_code(reply: str, test: str, timeout: float = 10.0) -> bool:
    """The first code block of the reply, then the item's asserts, in a fresh interpreter (isolated
    mode, empty working directory, time limit). False when there is no block or anything fails."""
    import subprocess
    import tempfile
    m = re.search(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)(?:```|$)", reply or "", re.S)
    if not m:
        return False
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", m.group(1) + "\n" + test], cwd=d, capture_output=True, timeout=timeout,
                               env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
        except subprocess.TimeoutExpired:
            return False
    return p.returncode == 0


def judge10(sc: dict, row: dict) -> dict:
    from hgai11.checks import FORM_DEFECTS, check_reply
    from hgai11.langs import detect_lang
    from scripts.eval_rel9 import loops, salad
    lang, rs = sc["lang"], row["replies"]
    ns = [markers(r, lang) for r in rs]
    tones = [tone_ok(w, n, r, lang) for w, n, r in zip(sc["tone"], ns, rs)]
    last = rs[-1]
    got = detect_lang(last, lang) or ""
    lang_ok = got[:2] == lang[:2] or sc["kind"] in NO_LANG
    if sc.get("mid_lang"):   # every reply after the request is in the requested language
        lang_ok = lang_ok and all((detect_lang(x, lang) or "")[:2] == lang[:2] for x in rs)
    # The prose is checked for form defects; a code block is not prose (it repeats the function name the question
    # gave, which read as an "echo" of the question). The code itself is judged by running it ("exec").
    prose = re.sub(r"```.*?(?:```|$)", " ", last, flags=re.S).strip() if "```" in last else last
    form = [] if sc["kind"] == "format" or not prose else \
        sorted(set(check_reply(sc["turns"][-1], prose, kind="free", lang=lang, finish_reason="stop").reasons) & FORM_DEFECTS)
    if "```" in last:   # "이 함수면 돼." before a block repeats the question's words by design: not an echo
        form = [x for x in form if x != "echo"]
    if sc["kind"] in NO_LANG:
        form = [x for x in form if x not in ("language_mismatch", "mixed_script")]
    r = {"markers": ns, "tones": tones, "tone": None if set(tones) == {None} else all(t is not False for t in tones),
         "loop": any(loops(re.sub(r"```.*?(?:```|$)", " ", x, flags=re.S)) for x in rs), "empty": any(not x.strip() for x in rs), "lang_ok": lang_ok,
         "form_defects": form, "salad": sc["kind"] in ("chat", "plain", "context", "tech", "catreq", "lang", "ability", "story") and salad(sc, last),
         "need": all(re.search(x, last) for x in sc["need"]) if sc.get("need") else None,
         "fit": bool(re.search(sc["fit"], last)) if sc.get("fit") else None,
         "register": bool(re.search(sc["formal"], last)) if sc.get("formal") else None,
         "mid": all(re.search(p, x) for p, x in zip(sc["mid_need"], rs) if p) if sc.get("mid_need") else None,
         "confused": any(re.search(x, last, re.I) for x in sc.get("forbid", [])) if sc.get("forbid") else None,
         "exec": run_code(last, sc["exec"]) if sc.get("exec") else None}
    # REL-13 tool intent: the value of the model's own <calc> call (None: no call). Recorded apart from content,
    # which judges the reply as given (in Raw an unexecuted call is not an answer).
    # Hybrid removes an executed call from the reply, so its calls are read from the trace ("tools").
    from hgai11.tools import evaluate, first_call
    calls = [c for turn in (row.get("tools") or []) for c in turn]
    last_calls = (row.get("tools") or [[]])[-1] if row.get("tools") else []
    call = first_call(last)
    exprs = [c["expr"] for c in last_calls] or ([call[0]] if call else [])
    asks = "answer" in sc
    r["tool_call"] = bool(exprs) if asks else None                                    # the model asked for the tool
    r["tool_intent"] = (evaluate(exprs[0]) == sc["answer"]) if asks and exprs else None  # ... with the right expression
    r["tool_ran"] = (bool(last_calls) and all(c.get("ran", c.get("value") is not None) for c in last_calls)) if asks and exprs else None
    # a call where no calculation was asked (daily chat, code, translation): never wanted
    # (REL-11 arithmetic items carry "need" patterns, not "answer": still calculation requests)
    r["tool_unneeded"] = None if asks or sc["kind"] in ("arith", "arith_first") else bool(calls or any(first_call(x) for x in rs))
    detail = (row.get("details") or [None])[-1] or ""
    r["answered_by"] = ("rule" if detail.startswith("calculator") else "tool" if r["tool_ran"] else
                        "model" if (row.get("source") or [None])[-1] == "neural" else "other") if asks else None
    r["sound"] = lang_ok and not (r["loop"] or r["empty"] or r["salad"] or form)
    keys = ("need", "fit", "register", "mid", "exec")
    r["content"] = None if all(r[k] is None for k in keys) else \
        r["sound"] and all(r[k] is not False for k in keys) and not r["confused"]
    r["ok"] = r["sound"] and r["content"] is not False and r["tone"] is not False and not r["confused"]
    return r


def rate(rs, k):
    rs = [r for r in rs if r.get(k) is not None]
    return round(sum(bool(r[k]) for r in rs) / len(rs), 3) if rs else None


def summary10(rows: list[dict]) -> dict:
    kind, lang, rel, topic = (defaultdict(list) for _ in range(4))
    for r in rows:
        kind[r["kind"]].append(r)
        lang[r["lang"]].append(r)
        if r.get("relation"):
            rel[r["relation"]].append(r)
        if r.get("topic"):
            topic[f"{r['kind']}/{r['topic']}"].append(r)
    turn = defaultdict(list)
    for r in rows:
        for w, t in zip(r["want"], r["tones"]):
            if t is not None:
                turn[w].append({"t": t})
    neural = [r for r in rows if r["source"][-1] == "neural"]
    chat = kind["chat"]
    return {"ok": rate(rows, "ok"), "tone_ok": rate(rows, "tone"), "content_ok": rate(rows, "content"), "sound": rate(rows, "sound"),
            "tone_turns": {w: rate(v, "t") for w, v in sorted(turn.items())},
            "chat_cat": rate(chat, "tone"), "chat_fit": rate(chat, "fit"), "tech_content": rate(kind["tech"], "content"),
            "clean_tone": rate([r for k in CLEAN for r in kind[k]], "tone"), "plain_tone": rate(kind["plain"], "tone"),
            "mixed_tone": rate(kind["mixed"], "tone"), "switch_tone": rate(kind["switch"], "tone"), "formal_tone": rate(kind["formal"], "tone"),
            "exec_ok": rate(kind["code_exec"], "exec"), "arith_content": rate(kind["arith"], "content"), "format_content": rate(kind["format"], "content"),
            "knowledge_content": rate(kind["knowledge"], "content"), "catchat_tone": rate(kind["catchat"], "tone"),
            "ko_cat_tone": rate([r for r in kind["catchat"] if r["lang"] == "ko"], "tone"),
            "code_content": rate(kind["code"], "content"), "translate_content": rate(kind["translate"], "content"),
            "formal_content": rate(kind["formal"] + kind["rewrite"], "content"), "context_content": rate(kind["context"], "content"),
            "identity_content": rate(kind["identity"], "content"), "identity_confused": rate(kind["identity"], "confused"),
            "identity_by_relation": {k: rate(v, "content") for k, v in sorted(rel.items())},
            "by_topic": {k: rate(v, "content") for k, v in sorted(topic.items())},
            "lang_ok": rate(rows, "lang_ok"), "loop": rate(rows, "loop"), "salad": rate(rows, "salad"), "empty": rate(rows, "empty"),
            "by_kind_ok": {k: rate(v, "ok") for k, v in sorted(kind.items())}, "by_lang_ok": {k: rate(v, "ok") for k, v in sorted(lang.items())},
            "by_lang_tone": {k: rate(v, "tone") for k, v in sorted(lang.items())},
            "clarify_content": rate(kind["clarify"], "content"), "code_read_content": rate(kind["code_read"], "content"),
            "code_err_content": rate(kind["code_err"], "content"), "fact_content": rate(kind["fact"], "content"),
            "tool_call": rate(rows, "tool_call"), "tool_intent": rate(rows, "tool_intent"), "tool_ran": rate(rows, "tool_ran"),
            "tool_unneeded": rate(rows, "tool_unneeded"),
            # REL-15: exact copy of a value never seen in training, by stage and value kind, and apart for values the
            # prompt still held (a value cut out of the prompt cannot be copied); honesty when nothing was said
            "copy_content": rate(kind["copy"], "content"),
            "copy_by_stage": {k: rate([r for r in kind["copy"] if r.get("stage") == k], "content") for k in ("s1", "s2", "s3", "s4")},
            "copy_by_value_kind": {k: rate([r for r in kind["copy"] if r.get("vkind") == k], "content") for k in ("pet", "place", "number", "string")},
            "copy_visible_share": rate([{"v": r["visible"]} for r in kind["copy"] if r.get("visible") is not None], "v"),
            "copy_when_visible": rate([r for r in kind["copy"] if r.get("visible")], "content"),
            "copy_when_cut": rate([r for r in kind["copy"] if r.get("visible") is False], "content"),
            "copy_confused": rate(kind["copy"], "confused"),
            "notsaid_content": rate(kind["notsaid"], "content"),
            "tonetask_ok": rate(kind["tonetask"], "ok"), "tonetask_tone": rate(kind["tonetask"], "tone"),
            "tonetask_content": rate(kind["tonetask"], "content"),
            "tonemulti_tone": rate(kind["tonemulti"], "tone"), "tonemulti_content": rate(kind["tonemulti"], "content"),
            # final answers of the calculation items, by who answered: runtime calculator, model + tool, model alone
            "answer_ok": rate([r for r in rows if r.get("answered_by")], "content"),
            "answered_by": {b: round(sum(r.get("answered_by") == b for r in rows) / max(1, sum(bool(r.get("answered_by")) for r in rows)), 3)
                            for b in ("rule", "tool", "model", "other")},
            "answer_ok_by": {b: rate([r for r in rows if r.get("answered_by") == b], "content") for b in ("rule", "tool", "model", "other")},
            # replies written by the model, apart from those the runtime supplied
            "neural_share": round(len(neural) / len(rows), 3) if rows else None, "ok_neural_only": rate(neural, "ok"),
            "ok_runtime_only": rate([r for r in rows if r["source"][-1] != "neural"], "ok"), "max_seconds": max((r["seconds"] for r in rows), default=None)}


def judge(a) -> int:
    from scripts import eval_rel9
    d = json.loads(Path(a.replies).read_text(encoding="utf-8"))
    rep = {k: d[k] for k in ("mode", "seeds", "label", "runtime", "meta")} | {"sets": {}}
    for name, got in d["sets"].items():
        items = {r["id"]: r for r in map(json.loads, SETS[name].open(encoding="utf-8"))}
        rows = []
        for g in got:
            sc = items[g["id"]]
            base = {"id": sc["id"], "kind": sc["kind"], "lang": sc["lang"], "relation": sc.get("relation"), "topic": sc.get("topic"),
                    "turns": sc["turns"], **{k: g[k] for k in ("seed", "replies", "source", "seconds")}, "tools": g.get("tools"), "details": g.get("details"),
                    "stage": sc.get("stage"), "vkind": sc.get("vkind"), "visible": g.get("visible")}
            if name == "hgsoft":   # HGSoft knowledge (hgai11/gen/hgsoft_kb): keys, unknown, premise; rule answers kept apart
                from hgai11.gen.hgsoft_kb import judge as judge_kb
                rows.append(base | {"facts": sc["facts"], "fact_kind": sc.get("fact_kind")} | judge_kb(sc, g["replies"], g["source"]))
            elif name in TONE_SETS:
                rows.append(base | {"want": sc["tone"]} | judge10(sc, g))
            else:
                j = eval_rel9.judge(sc, g["replies"][-1])
                if sc["kind"] == "plain" and len(g["replies"]) > 2:
                    j["cat"] = any(eval_rel9.judge(sc, r)["cat"] for r in g["replies"][1:])
                    j["ok"] = j["ok"] and not j["cat"]
                rows.append(base | {"neural": g["source"][-1] == "neural"} | j)
        if name == "hgsoft":
            from hgai11.gen.hgsoft_kb import summarize as summarize_kb
            rep["sets"][name] = {"summary": summarize_kb(rows), "rows": rows}
            continue
        rep["sets"][name] = {"summary": summary10(rows) if name in TONE_SETS else eval_rel9.summarize(rows), "rows": rows}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, v in rep["sets"].items():
        print(f"## {rep['label']} / {rep['mode']} / {rep['runtime']} / {name}\n{json.dumps(v['summary'], ensure_ascii=False)}")
        if a.show:
            for r in v["rows"]:
                if r["seed"] == 0:
                    print(f"[{r['id']}] {'ok ' if r['ok'] else 'BAD'} " + " | ".join(f"{q} -> {x[:140]!r}" for q, x in zip(r["turns"], r["replies"])))
    return 0


def table(a) -> int:
    cols = {}
    for p in sorted([*Path(a.dir).rglob("rel10.json"), *Path(a.dir).rglob("rel15_w320.json")]):
        d = json.loads(p.read_text(encoding="utf-8"))
        cols[(d["mode"], d["runtime"], d["label"])] = {n: v["summary"] for n, v in d["sets"].items()}
    for p in sorted(Path(a.dir).rglob("eval.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for mode, v in d["modes"].items():
            s = v["summary"]
            core = {"strict": s["all"].get("strict"), "neural_share": s["all"].get("neural_share")}
            core |= {k: x.get("strict") for k, x in s.get("by_set", {}).items()} | {f"strict_{k}": x.get("strict") for k, x in s.get("by_lang", {}).items()}
            inp = s.get("input_defects") or {}
            core |= {"inputs_repetition": round(inp.get("severe_repetition", 0) / inp["n"], 3) if inp.get("n") else None}
            cols.setdefault((mode, a.head, d.get("label")), {})["core"] = core
    out = {}
    for mode in ("raw", "guarded", "hybrid"):
        keys = [k for k in cols if k[0] == mode]
        for st in ("core", "rel9", "rel10", "rel11", "rel12", "rel13", "rel14", "rel15", "hgsoft"):
            ks = sorted((k for k in keys if st in cols[k]), key=lambda k: (k[2], k[1]))
            if not ks:
                continue
            print(f"\n### {mode} / {st}\n\n| metric | " + " | ".join(f"{k[2]} @{k[1]}" for k in ks) + " |\n|" + "---|" * (len(ks) + 1))
            for m in cols[ks[0]][st]:
                vs = [cols[k][st].get(m) for k in ks]
                if isinstance(vs[0], dict):
                    for s in vs[0]:
                        print(f"| {m}.{s} | " + " | ".join(str((v or {}).get(s)) for v in vs) + " |")
                else:
                    print(f"| {m} | " + " | ".join(map(str, vs)) + " |")
            out[f"{mode}/{st}"] = {f"{k[2]}@{k[1]}": cols[k][st] for k in ks}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--mode", required=True, choices=["raw", "guarded", "hybrid"])
    g.add_argument("--sets", default=",".join(n for n, p in SETS.items() if p.exists()))
    g.add_argument("--seeds", type=int, default=2)
    g.add_argument("--label", default="")
    g.add_argument("--runtime", default="head")
    g.add_argument("--calc-rules", default="words", choices=["basic", "words", "off"], help="runtime calculator (hgai11/calc_words.py)")
    g.add_argument("--tool-calls", default="on", choices=["on", "off"], help="Hybrid runs the model's own <calc> calls")
    j = sub.add_parser("judge")
    j.add_argument("replies")
    j.add_argument("--show", action="store_true")
    t = sub.add_parser("table")
    t.add_argument("dir")
    t.add_argument("--head", default="head", help="runtime label of the eval.json files")
    for p in (g, j, t):
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"generate": generate, "judge": judge, "table": table}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

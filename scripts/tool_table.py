"""Table of the tool experiment (tool_experiment.yml): one column per configuration (model, mode, calculator
level, tool calls), the calculation items' metrics apart from the rest, and core for the runtime regression."""
import json
import sys
from pathlib import Path

ROWS = [("ok", "ok"), ("arith_content", "arith content"), ("fact_content", "fact content"), ("format_content", "exact format"),
        ("answer_ok", "final answer (calc items)"), ("tool_call", "tool call rate"), ("tool_intent", "expression right"),
        ("tool_ran", "executed"), ("tool_unneeded", "unneeded call (no calc asked)"), ("context_content", "context"),
        ("exec_ok", "code exec"), ("clarify_content", "clarify"), ("plain_tone", "plain tone"), ("formal_tone", "formal tone")]


def main(root):
    cols = {}
    for d in sorted(Path(root).glob("tool-*")):
        lab = d.name[5:]
        f = d / "rel10.json"
        if f.exists():
            cols[lab] = json.loads(f.read_text(encoding="utf-8"))
    for st in ("rel12", "rel13", "rel10", "rel11"):
        ks = [k for k in cols if st in cols[k]["sets"]]
        if not ks:
            continue
        print(f"\n### {st}\n\n| metric | " + " | ".join(ks) + " |\n|" + "---|" * (len(ks) + 1))
        for key, name in ROWS:
            vals = [cols[k]["sets"][st]["summary"].get(key) for k in ks]
            if any(v is not None for v in vals):
                print(f"| {name} | " + " | ".join("" if v is None else str(v) for v in vals) + " |")
        # an unneeded call that the runtime executed (Hybrid with tool calls on) changed the reply; one it did not is only text
        vals = []
        for k in ks:
            rows = [r for r in cols[k]["sets"][st].get("rows", []) if r.get("tool_unneeded")]
            ran = [r for r in rows if any(c.get("ran") for t in (r.get("tools") or []) for c in t)]
            vals.append(f"{len(ran)} / {len(rows)}")
        print("| unneeded calls executed / made | " + " | ".join(vals) + " |")
        for b in ("rule", "tool", "model", "other"):
            vals = [(cols[k]["sets"][st]["summary"].get("answered_by") or {}).get(b) for k in ks]
            oks = [(cols[k]["sets"][st]["summary"].get("answer_ok_by") or {}).get(b) for k in ks]
            if any(vals):
                print(f"| answered by {b} (share / right) | " + " | ".join(f"{v} / {o}" for v, o in zip(vals, oks)) + " |")
    print("\n### every call where no calculation was asked\n")
    for k, c in cols.items():
        for st, v in c["sets"].items():
            for r in v.get("rows", []):
                if r.get("tool_unneeded") and r.get("seed", 0) == 0:
                    ran = [x for t in (r.get("tools") or []) for x in t]
                    print(f"- {k} / {st} / {r['id']} ({r['kind']}): {r['turns'][-1][:80]!r} -> {r['replies'][-1][:160]!r}; calls {ran}")
    core = {}
    for d in sorted(Path(root).glob("tool-*")):
        f = d / "eval.json"
        if f.exists():
            core[d.name[5:]] = json.loads(f.read_text(encoding="utf-8"))
    if core:
        ks = list(core)
        print("\n### core (runtime regression)\n\n| metric | " + " | ".join(ks) + " |\n|" + "---|" * (len(ks) + 1))
        sm = {k: next(iter(core[k]["modes"].values()))["summary"] for k in ks}
        for name, get in [("strict", lambda s: s["all"]["strict"]), ("lang_ok", lambda s: s["all"]["lang_ok"]),
                          ("checks_ok", lambda s: s["all"]["checks_ok"]), ("neural_share", lambda s: s["all"]["neural_share"])] + \
                [(f"set {x}", (lambda x: lambda s: s["by_set"].get(x, {}).get("strict"))(x)) for x in ("answers", "web", "skills", "persona", "inputs")] + \
                [(f"strict {x}", (lambda x: lambda s: s["by_lang"].get(x, {}).get("strict"))(x)) for x in ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")] + \
                [(f"kind {x}", (lambda x: lambda s: s["by_kind"].get(x, {}).get("strict"))(x)) for x in sorted({kk for k in ks for kk in sm[k]["by_kind"]})]:
            vals = []
            for k in ks:
                try:
                    vals.append(get(sm[k]))
                except (KeyError, TypeError):
                    vals.append(None)
            print(f"| {name} | " + " | ".join("" if v is None else str(v) for v in vals) + " |")


if __name__ == "__main__":
    main(sys.argv[1])

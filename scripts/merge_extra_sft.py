#!/usr/bin/env python3
"""Build one SFT variant of the A/B/C/D ablation from a built SFT directory, in place.

    python scripts/merge_extra_sft.py --sft-dir work/build/sft \
        --add data/sft_v12/inputs_20261218.jsonl:25000 --add data/sft_v12/state_20261218.jsonl:8000 \
        [--math-share 0.15] [--drop-foreign-identity] --out work/reports/variant_merge.json

1. Every row of train/val that overlaps an evaluation item is dropped (EvalGuard: all
   evaluation sets, the held-out input suite and the regression sets included).
2. --math-share: after the additions, math rows (category math/mathcode, source
   external-math) are sampled down so they make at most this share of train.jsonl.
3b. --drop-direct-arith: rows that answer a calculation needing a carry, a borrow or a
   multi-digit product in one step are dropped (the working is taught by data/sft_rel/arith_steps_*).
3. --drop-foreign-identity: rows whose reply claims another assistant's identity
   ("I am ChatGPT", "Open Assistant", "as a language model") are dropped.
4. --add FILE[:N]: N rows (all when N is omitted) of a generated set are added, by
   dialogue group, after the same overlap filter; about 5% of the added groups go to
   val.jsonl so validation loss covers them too. An N larger than the file repeats whole
   copies of it (reported as added_repeats), so a hand-written set of a few dozen
   dialogues is not lost in a mix of tens of thousands.
5. --cat-voice RATE: the cat voice is put on that share of the conversational replies of
   the generated bulk, so the model's own replies keep it (see restyle below).
6. --ko-nyang: every eligible Korean reply, of every set, speaks 냥체 at least once
   (hgai11/gen/nyang_ko.py). Calculations, translations, code, exact answers and dialogues
   where the user asked for a plain tone stay as they are. Korean is then left out of 5.
6b. --tone-policy (REL-10) instead of 5 and 6: everyday talk carries the cat voice, a factual or
   technical answer at most lightly, and code, translations, exact answers, formal text and replies
   after a plain-tone request none, in every set and language.
7. mix.json is rewritten so the added sets get their own share of the batches
   (sft_data.ADDED_MIX). --legacy-mix keeps the behaviour of runs before 2026-12-26, where
   they all shared the small "legacy" weight; use it only to resume or rebuild such a run.

The selection is seeded and reported (counts per source and category, sha256 of the
inputs), so a variant can be rebuilt exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hgai11.evalguard import EvalGuard  # noqa: E402
from hgai11.sft_data import MIX_PRESETS  # noqa: E402

FOREIGN = re.compile(r"\b(I am|I'm) (ChatGPT|an? (AI )?language model|Open ?Assistant|Claude|Bard|Gemini|LLaMA)|as an AI language model|"
                     r"OpenAI(?:'s)? (assistant|model)|Open Assistant|저는 ChatGPT|저는 (인공지능 )?언어 ?모델", re.I)


def read(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def write(p: Path, rows):
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def is_math(r) -> bool:
    return r.get("category") in ("math", "mathcode") or r.get("source") == "external-math"


def foreign(r) -> bool:
    return any(m["role"] == "assistant" and FOREIGN.search(m["content"]) for m in r["messages"])


def direct_arith(r) -> bool:
    """A user turn is one calculation that needs a carry, a borrow or a multi-digit product, and
    the reply gives the result in one step (at most one "="). A 26M model cannot carry in one step, so these rows
    teach a guess; data/sft_rel/arith_steps_* teaches the same calculations with the working."""
    from hgai11.arith import _PAIR_RE, _SYM_RE, _WORD, _WORD_RE
    if r.get("source") == "rel-arith-steps":
        return False
    ms = r["messages"]
    for i in range(len(ms) - 1):
        if ms[i]["role"] != "user" or ms[i + 1]["role"] != "assistant":
            continue
        q = ms[i]["content"]
        if re.search(r"\d{2,4}[-./]\d{1,2}[-./]\d{1,4}", q):
            continue   # a date, not a calculation
        m = _SYM_RE.search(q) or _WORD_RE.search(q) or _PAIR_RE.search(q)
        if not m or len(re.sub(r"\s", "", q.replace(m.group(0), ""))) > 24:
            continue   # the turn is a calculation, not a sentence that happens to contain one
        if m.re is _PAIR_RE:
            a, b, op = m.group(1), m.group(2), {"和": "+", "差": "-"}.get(m.group(3), "*")
        else:
            a, b, op = m.group(1), m.group(3), m.group(2)
            if m.re is _WORD_RE:
                op = next(o for w, o in _WORD if w.lower() == op.lower())
        if "<calc>" in ms[i + 1]["content"]:
            continue   # a tool call: the calculation is left to the calculator, no result is guessed (REL-14 fix:
                       # REL-13T lost 262 of its 1,520 tool rows to this filter)
        if hard_arith(a, op, b) and ms[i + 1]["content"].count("=") < 2:
            return True
    return False


def fact(x: int, op: str, y: int) -> bool:
    """A one-digit fact (7 + 6, 8 × 7, 13 - 8): learned as a fact, not worked out (REL-13). Its working would be
    the fact itself, so a one-step answer is what is taught (hgai11/gen/rel13 arith_fact)."""
    if op in "+*×xX":
        return x < 10 and y < 10
    if op in "-−":
        hi, lo = max(x, y), min(x, y)
        return lo < 10 and hi - lo < 10 and hi < 19
    return False


def ko_unnatural(r) -> str | None:
    """Why a Korean dialogue's replies are not natural 냥체 (eval_rel9's form checks), or None."""
    if (r.get("lang") or "ko") != "ko":
        return None
    from hgai11.gen.nyang_ko import polite_nyang
    from hgai11.persona import excessive, profile
    from scripts.eval_rel9 import _BROKEN
    for m in r["messages"]:
        if m["role"] != "assistant" or "```" in m["content"]:
            continue
        t = m["content"]
        if _BROKEN.search(t):
            return "broken_ending"
        if polite_nyang(t):
            return "yonyang"
        if excessive(profile(t, "ko"), t):
            return "excessive"
    return None


def hard_arith(a: str, op: str, b: str) -> bool:
    """Needs a carry, a borrow or a multi-digit product: what one-step answers get wrong."""
    try:
        x, y = abs(int(float(a))), abs(int(float(b)))
    except ValueError:
        return False
    if fact(x, op, y):
        return False
    if op == "+":
        return any(int(p) + int(q) >= 10 for p, q in zip(str(x).zfill(4)[::-1], str(y).zfill(4)[::-1]))
    if op in "-−":
        hi, lo = max(x, y), min(x, y)
        return any(int(p) < int(q) for p, q in zip(str(hi).zfill(4)[::-1], str(lo).zfill(4)[::-1]))
    if op in "*×xX":
        return x >= 10 and y >= 10 or x * y >= 100
    return False   # division answers are checked by the multiplication in the reply


# Categories whose replies are ordinary conversation, where the cat voice belongs. The
# hand-written sets are never restyled: rel-release, v12-persona, the emotion and multi-turn
# sets place a plain reply on purpose (plain_session, the closing turn of emo_switch), and
# that boundary is what they teach.
VOICE_CATEGORIES = frozenset({"daily", "conversation", "multiturn", "knowledge", "identity",
                              "uncertainty", "emotion", "instruction", "context"})
HAND_WRITTEN = ("rel-", "rel10-", "rel11-", "rel12-", "rel13-", "rel14-", "rel15-", "v12-persona")
# Answers scored on their form: an exact value, a list, a translation, code output, a
# calculation. "수박, 키위, 복숭아냥." is a wrong list, so these are never restyled.
FORMAT_CHECKED = frozenset({"exact", "list", "code_exec", "translation", "arith", "arith_first"})
_FENCE = re.compile(r"```|^\s*[\d\s.,:+×÷=/-]+$")


def voice_eligible(r) -> bool:
    """Is this a row whose replies may carry the cat voice?"""
    from hgai11.outputmode import exact_kind, plain_request
    if r.get("category") not in VOICE_CATEGORIES or str(r.get("source", "")).startswith(HAND_WRITTEN):
        return False
    if r.get("checked") in FORMAT_CHECKED or r.get("reply_lang"):
        return False
    for m in r["messages"]:
        if m["role"] == "user" and (exact_kind(m["content"]) or plain_request(m["content"]) is not None):
            return False   # the user asked for a plain or exact answer; the style would be a defect
    return True


def restyle(rows, rate: float, rng) -> int:
    """Put the cat voice on `rate` of the eligible replies, in place; return how many changed.

    The model reproduces the share of its training data: trained on a mix carrying the voice
    on 17-28% of replies, the RSA model carried it on 14.7% of its own (reports/release/rel9).
    A reply that already speaks like a cat is left alone (common.cat is idempotent) and one
    that would end up overdone (persona.excessive) is reverted, so the style never piles up.
    """
    from hgai11.gen.common import cat
    from hgai11.persona import excessive, profile
    changed = 0
    for r in rows:
        if not voice_eligible(r):
            continue
        lang = r.get("lang", "ko")
        for m in r["messages"]:
            if m["role"] != "assistant" or _FENCE.search(m["content"]) or rng.random() >= rate:
                continue
            p = profile(m["content"], lang)
            if p["total"]:
                continue
            new = cat(m["content"], lang)
            if new != m["content"] and not excessive(profile(new, lang), new):
                m["content"] = new
                changed += 1
    return changed


def voice_share(rows) -> dict:
    """Share of assistant replies carrying the cat voice: over every reply, over the
    conversational replies alone (the share the model learns to speak with), per language."""
    from hgai11.persona import profile
    by, elig = {}, [0, 0]
    for r in rows:
        lang = r.get("lang", "ko")
        ok = voice_eligible(r)
        for m in r["messages"]:
            if m["role"] != "assistant":
                continue
            voiced = bool(profile(m["content"], lang)["total"])
            d = by.setdefault(lang, [0, 0])
            d[0] += 1
            d[1] += voiced
            if ok:
                elig[0] += 1
                elig[1] += voiced
    tot = [sum(v[0] for v in by.values()), sum(v[1] for v in by.values())]
    return {"all": round(tot[1] / tot[0], 4) if tot[0] else None,
            "conversational": round(elig[1] / elig[0], 4) if elig[0] else None,
            "by_lang": {k: round(v[1] / v[0], 4) for k, v in sorted(by.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", required=True)
    ap.add_argument("--add", action="append", default=[], help="FILE[:N]")
    ap.add_argument("--protect-arith", action="store_true", help="New training only. Preserve original mix on resume.")
    ap.add_argument("--grow-db", help="read-only server check of Grow exports")
    ap.add_argument("--grow", default=None, help="HGAI Grow export directory (grow-v* versions, verified)")
    ap.add_argument("--math-share", type=float, default=None)
    ap.add_argument("--drop-foreign-identity", action="store_true")
    ap.add_argument("--drop-direct-arith", action="store_true",
                    help="drop rows answering a carry/borrow/multi-digit calculation in one step (no working)")
    ap.add_argument("--cat-voice", type=float, default=None,
                    help="share of the eligible conversational replies that carry the cat voice")
    ap.add_argument("--ko-nyang", action="store_true",
                    help="냥체 on every eligible Korean reply of every set")
    ap.add_argument("--tone-policy", action="store_true",
                    help="REL-10: the tone of every reply follows its situation (hgai11/gen/tone_policy.py); replaces --cat-voice and --ko-nyang")
    ap.add_argument("--mix-preset", choices=sorted(MIX_PRESETS), default="rel9", help="batch shares of the added sets (sft_data.MIX_PRESETS)")
    ap.add_argument("--legacy-mix", action="store_true",
                    help="reproduce runs before 2026-12-26: added sets share the legacy weight")
    ap.add_argument("--drop-source", action="append", default=[],
                    help="leave out the added rows of this source (REL13T: rel13-arith, answered by rel13-tool instead)")
    ap.add_argument("--ko-quality", action="store_true", help="drop Korean dialogues with broken endings, 요냥 or too much character")
    ap.add_argument("--reply-cap", type=int, default=0, help="keep each final reply at most N times (identity exempt)")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.tone_policy and (a.ko_nyang or a.cat_voice is not None):
        ap.error("--tone-policy decides the voice of every reply: use it without --cat-voice and --ko-nyang")
    rng = random.Random(a.seed)
    d = Path(a.sft_dir)
    g = EvalGuard()
    rep = {"sft_dir": str(d), "args": vars(a), "dropped": Counter(), "added": {}, "inputs_sha256": {}}
    sets = {}
    for name in ("train", "val"):
        kept = []
        for r in read(d / f"{name}.jsonl"):
            if g.messages_reason(r["messages"]):
                rep["dropped"][f"{name}:eval_overlap"] += 1
            elif a.drop_foreign_identity and foreign(r):
                rep["dropped"][f"{name}:foreign_identity"] += 1
            elif a.drop_direct_arith and direct_arith(r):
                rep["dropped"][f"{name}:direct_arith"] += 1
            else:
                kept.append(r)
        sets[name] = kept
    for spec in a.add:
        path, _, n = spec.partition(":")
        p = Path(path)
        rep["inputs_sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        rows = [r for r in read(p) if not g.messages_reason(r["messages"])]
        rep["dropped"][f"{p.name}:eval_overlap"] += len(read(p)) - len(rows)
        if a.drop_source:
            k = len(rows)
            rows = [r for r in rows if r.get("source") not in a.drop_source]
            rep["dropped"][f"{p.name}:drop_source"] += k - len(rows)
        if a.drop_direct_arith:
            k = len(rows)
            rows = [r for r in rows if not direct_arith(r)]
            rep["dropped"][f"{p.name}:direct_arith"] += k - len(rows)
        rng.shuffle(rows)
        if n:
            n = int(n)
            if n > len(rows) and rows:
                # A hand-written set of a few dozen dialogues would otherwise be 0.5% of the mix
                # and leave no trace. Whole copies keep every group on one side of the val split.
                rep["added_repeats"] = {**rep.get("added_repeats", {}), p.name: round(n / len(rows), 2)}
                rows = (rows * (n // len(rows) + 1))[:n]
            else:
                rows = rows[:n]
        groups = sorted({r["group"] for r in rows})
        val_groups = set(rng.sample(groups, max(1, int(len(groups) * a.val_frac)))) if groups else set()
        sets["train"] += [r for r in rows if r["group"] not in val_groups]
        sets["val"] += [r for r in rows if r["group"] in val_groups]
        rep["added"][p.name] = {"rows": len(rows), "val_rows": sum(r["group"] in val_groups for r in rows)}
    if a.grow:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from hgai_grow.dataset import load_sft
        grow, grep = load_sft(a.grow)
        from scripts.grow_handover_check import check
        audit = check(a.grow, g, a.grow_db)
        if not audit["ok"] or any(audit[k] != v for k, v in grep.items()):
            raise ValueError("Grow handover rejected or changed during verification")
        rows = [r for r in grow if not g.messages_reason(r["messages"])]
        rep["dropped"]["grow:eval_overlap"] += len(grow) - len(rows)
        groups = sorted({r["group"] for r in rows})
        val_groups = set(rng.sample(groups, max(1, int(len(groups) * a.val_frac)))) if groups else set()
        sets["train"] += [r for r in rows if r["group"] not in val_groups]
        sets["val"] += [r for r in rows if r["group"] in val_groups]
        rep["added"]["grow"] = {"rows": len(rows), "val_rows": sum(r["group"] in val_groups for r in rows), **grep}
    if a.protect_arith or a.grow:
        from hgai11.arith_holdout import overlaps, reserved
        pairs = reserved()
        for split, rows in sets.items():
            sets[split] = [r for r in rows if not any(overlaps(r["messages"], pairs))]
            rep["dropped"][split + ":arith_holdout"] += len(rows) - len(sets[split])
    if a.math_share is not None:
        train = sets["train"]
        math = [r for r in train if is_math(r)]
        other = [r for r in train if not is_math(r)]
        cap = int(a.math_share * len(other) / (1 - a.math_share))
        if len(math) > cap:
            rng.shuffle(math)
            rep["dropped"]["train:math_downsample"] = len(math) - cap
            math = math[:cap]
        sets["train"] = other + math
    if a.cat_voice is not None:
        before = voice_share(sets["train"])
        changed = sum(restyle([r for r in rows if not (a.ko_nyang and r.get("lang", "ko") == "ko")],
                              a.cat_voice, rng) for rows in sets.values())
        rep["cat_voice"] = {"rate": a.cat_voice, "replies_restyled": changed,
                            "before": before, "after": voice_share(sets["train"])}
    if a.ko_nyang:
        from hgai11.gen import nyang_ko
        before = nyang_ko.share(sets["train"])
        # its own generator: the row order and the other languages stay those of the control
        krng = random.Random(a.seed + 1)
        changed = sum(nyang_ko.apply(rows, krng, blocked=g.answer_reason) for rows in sets.values())
        rep["ko_nyang"] = {"replies_changed": changed, "before": before, "after": nyang_ko.share(sets["train"])}
    if a.tone_policy:
        from hgai11.gen import tone_policy
        before = tone_policy.share(sets["train"])
        trng = random.Random(a.seed + 2)
        changed = Counter()
        for rows in sets.values():
            changed.update(tone_policy.apply(rows, trng, blocked=g.answer_reason))
        rep["tone_policy"] = {"replies_changed": dict(changed), "before": before, "after": tone_policy.share(sets["train"])}
    if a.ko_quality:
        # REL-14: Korean replies with a broken ending (을냥, 습니냥), 요냥, or too much character (excessive) teach
        # those forms; measured in data/sft_v12/inputs (323 broken of 6,970), state, halluc, release, persona.
        q = Counter()
        for split, rows in sets.items():
            keep = []
            for r in rows:
                why = ko_unnatural(r)
                if why:
                    q[f"{split}:{why}:{r.get('source')}"] += 1
                else:
                    keep.append(r)
            sets[split] = keep
        rep["ko_quality"] = dict(q.most_common())
    if a.reply_cap:
        # REL-14: one reply said in many situations is learned as a template and comes back where it does not fit
        # (REL13T answered Korean keyboard mash with "좋아! 더 이야기하고 싶은 게 있으면 말해 줘."). Each final
        # reply is kept at most N times across the mix; identity answers are the same by design and are exempt.
        seen, dropped = Counter(), Counter()
        for split in ("train", "val"):
            keep = []
            for r in sets[split]:
                last = next((m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant"), "")
                key = re.sub(r"[\W_]+", "", last).lower()   # digits stay: "계산하면 42다냥" and "...56다냥" differ
                if "identity" in (r.get("source") or "") or len(key) < 6:
                    keep.append(r)
                    continue
                seen[key] += 1
                if seen[key] > a.reply_cap:
                    dropped[r.get("source")] += 1
                else:
                    keep.append(r)
            sets[split] = keep
        rep["reply_cap"] = {"cap": a.reply_cap, "dropped_by_source": dict(dropped.most_common())}
    mix_path = d / "mix.json"
    if a.legacy_mix:
        from hgai11.sft_data import ADDED_MIX
        for rows in sets.values():
            for r in rows:
                if r.get("source") in ADDED_MIX:
                    r["family"] = "legacy"
    elif mix_path.is_file():
        from hgai11.sft_data import added_mix
        rep["mix"] = added_mix(sets["train"], json.loads(mix_path.read_text(encoding="utf-8")), preset=a.mix_preset)
        mix_path.write_text(json.dumps(rep["mix"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rng.shuffle(sets["train"])
    for name, rows in sets.items():
        write(d / f"{name}.jsonl", rows)
    t = sets["train"]
    rep["train_rows"], rep["val_rows"] = len(t), len(sets["val"])
    rep["math_share"] = round(sum(is_math(r) for r in t) / max(1, len(t)), 4)
    rep["by_source"] = Counter(r.get("source") for r in t).most_common()
    rep["by_category"] = Counter(r.get("category") for r in t).most_common()
    rep["dropped"] = dict(rep["dropped"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("train_rows", "val_rows", "math_share", "dropped", "added", "cat_voice", "ko_nyang", "tone_policy", "mix")
                      if k in rep}, ensure_ascii=False))


if __name__ == "__main__":
    main()

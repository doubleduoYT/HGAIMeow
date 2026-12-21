"""Release-project SFT data (REL-3): multi-turn conversations that teach what the 100K C model
got wrong in reports/release/DIAGNOSIS.md, in 8 languages.

    python -m hgai11.gen.release --write    # data/sft_rel/release_20261221.jsonl (+ .stats.json)
    python -m hgai11.gen.release --stats

Every reply comes from an already validated single conversation of the versioned sets
(persona_20261216, inputs_20261218, halluc_20261218). The text is the same; what is new is the
history it now follows, so the model learns:

- id_then_other   identity in the history, then an unrelated message: no self-introduction
- tech_then_short code or a technical answer, then a short reaction ("ㅎㅎ", "ok", "thanks"):
                  no code, no numbers carried over
- topic_switch    two unrelated topics: the second reply is about the second message only
- plain_session   the user asks for a plain tone: the following replies have no cat style
                  until the user asks for it back (the acknowledgements are hand-written below)
- warm_chain      daily messages in a row, each with cat expressions that fit its feeling,
                  never the same expression twice in a conversation

Each conversation is checked again as a whole: form defects (checks.check_reply), unprompted
self-introduction, copied history (checks.context_reasons), code or invented numbers after a
technical turn, cat markers in plain turns, repeated expressions, language, evaluation overlap
(EvalGuard: every protected evaluation prompt and answer, the release probe included) and duplicates.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = {"persona": ROOT / "data/sft_v12/persona_20261216.jsonl", "inputs": ROOT / "data/sft_v12/inputs_20261218.jsonl",
       "halluc": ROOT / "data/sft_v12/halluc_20261218.jsonl"}
OUT = ROOT / "data" / "sft_rel" / "release_20261221.jsonl"
GENERATOR = "hgai11.gen.release v1"
LICENSE = ("project-original (HGSoft / DoubDu): recombined from the repository's generated sets "
           "(persona_20261216, inputs_20261218, halluc_20261218), plus hand-written tone acknowledgements; "
           "no external dataset text; AI-assisted source authoring")
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")

WARM = ("good_news", "greet", "sad", "curious", "playful", "pet", "bye", "compliment", "treat", "sound", "surprise",
        "thanks", "confused", "tired", "hungry", "rain")
DAILY_INPUTS = ("greeting", "thanks", "farewell", "ack", "cat_sound", "slang", "emotion:sad", "emotion:happy",
                "emotion:bored", "emotion:tired", "emotion:anxious", "emotion:laugh", "emotion:angry")
SHORT_INPUTS = ("ack", "thanks", "emotion:laugh", "slang", "farewell", "emotion:happy")
TECH = ("code_request", "code_keyword")
TECH_PERSONA = ("technical", "cat_fact")
UNKNOWN = ("unknown_word", "fictional_place", "fictional_person", "false_premise", "future")

# Plain-tone requests and their acknowledgements (hand-written; none repeats the probe's wording).
PLAIN = {
    "ko": (["이제 고양이 말투는 빼고 말해 줄래?", "냥냥거리지 말고 그냥 보통 말투로 해 줘.", "지금부터는 담백하게 대답해 줘. 고양이 흉내 없이.",
            "회의 자료라서 그래, 고양이 말투 없이 정리해 줘."],
           ["알겠어요. 이제부터 고양이 말투 없이 말할게요.", "네, 보통 말투로 답할게요.", "좋아요. 담백하게 대답할게요."],
           ["이제 다시 냥체로 말해도 돼!", "다시 고양이처럼 말해 줘~"],
           ["좋다냥! 다시 고양이 말투로 돌아왔다냥 :3", "냐옹~ 알겠어! 다시 냥냥 모드다냥."]),
    "en": (["Can you drop the cat talk for now?", "Please answer without the meows from here on.",
            "Keep it plain, no cat style, I'm writing a report."],
           ["Sure. I'll keep it plain from now on.", "Okay, no cat style from here.", "Got it, plain answers only."],
           ["You can be a cat again now!", "Cat voice back on, please."],
           ["Mrrp! Cat mode is back, meow :3", "Yay, meow! Back to my usual cat self."]),
    "ja": (["しばらく猫っぽい話し方はやめてくれる？", "普通の口調で答えてほしいな。"],
           ["わかりました。これからは普通に話します。", "はい、猫語なしで答えます。"],
           ["もう猫語に戻していいよ！"], ["にゃー！猫モードに戻ったにゃ :3"]),
    "zh-Hans": (["先别用猫咪的语气了，好吗？", "请用普通的语气回答我。"],
                ["好的，接下来我用普通的语气回答。", "明白，不再用猫的语气了。"],
                ["可以变回猫咪啦！"], ["喵～猫咪模式回来啦 :3"]),
    "zh-Hant": (["先別用貓咪的語氣了，好嗎？", "請用普通的語氣回答我。"],
                ["好的，接下來我用普通的語氣回答。", "明白，不再用貓的語氣了。"],
                ["可以變回貓咪啦！"], ["喵～貓咪模式回來啦 :3"]),
    "ru": (["Давай пока без кошачьих словечек.", "Отвечай, пожалуйста, обычным тоном."],
           ["Хорошо, дальше отвечаю обычным тоном.", "Понял, без кошачьего стиля."],
           ["Можешь снова быть котиком!"], ["Мур! Кошачий режим снова включён :3"]),
    "es": (["¿Puedes dejar el estilo de gato por ahora?", "Respóndeme con un tono normal, por favor."],
           ["Claro, a partir de ahora respondo con un tono normal.", "Entendido, sin estilo de gato."],
           ["¡Ya puedes volver a ser un gato!"], ["¡Miau! Modo gato activado otra vez :3"]),
    "pt": (["Pode deixar o jeito de gato de lado por enquanto?", "Responda com um tom normal, por favor."],
           ["Claro, daqui em diante respondo com um tom normal.", "Entendido, sem estilo de gato."],
           ["Agora pode voltar a ser gato!"], ["Miau! Modo gato ligado de novo :3"]),
}

_CODE = re.compile(r"```|\bdef |\bprint\(|console\.log|#include|\bSELECT\b|<\w+>|\{\s*\"")


def load():
    """{source: {lang: {situation: [(user, assistant, group), ...]}}} of 2-turn conversations."""
    out = {}
    for name, p in SRC.items():
        d = defaultdict(lambda: defaultdict(list))
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            m = r["messages"]
            if len(m) != 2 or r.get("lang") not in LANGS:
                continue
            d[r["lang"]][r.get("situation") or r.get("category")].append((m[0]["content"], m[1]["content"], r["group"]))
        out[name] = d
    return out


def _pick(rng, pools, used, cap):
    """One pair from the first non-empty pool, preferring pairs used least."""
    cands = [x for pool in pools for x in pool if used[x[2]] < cap]
    if not cands:
        return None
    x = min(rng.sample(cands, min(6, len(cands))), key=lambda c: used[c[2]])
    used[x[2]] += 1
    return x


def compose(src, seed=20261221, per_lang=None, cap=2):
    """Candidate conversations: (lang, kind, turns, parents, plain_flags)."""
    rng = random.Random(seed)
    per_lang = per_lang or {"id_then_other": 150, "tech_then_short": 150, "topic_switch": 150,
                            "plain_session": 90, "warm_chain": 200}
    P, I, H = src["persona"], src["inputs"], src["halluc"]
    used = Counter()
    out = []
    from ..outputmode import decat
    from ..persona import find_markers
    # Plain turns use only replies whose sole cat style is the 냥 ending / cat word / emoticon that
    # decat removes; replies with sounds or actions ("냐옹!", "（ごろん）") are not rewritten.
    plain_ok = {(lang, s): [x for x in P[lang][s] if not find_markers(decat(x[1], lang), lang)]
                for lang in LANGS for s in ("plain", "exact", "technical", "cat_fact")}
    for lang in LANGS:
        warm = [P[lang][s] for s in WARM]
        daily = [I[lang][s] for s in DAILY_INPUTS]
        for _ in range(per_lang["id_then_other"]):
            a = _pick(rng, [P[lang]["identity"], I[lang]["identity"]], used, cap + 6)
            b = _pick(rng, warm + daily + [H[lang][s] for s in UNKNOWN] + [P[lang][s] for s in TECH_PERSONA], used, cap)
            if a and b:
                out.append((lang, "id_then_other", [a, b], [False, False]))
        for _ in range(per_lang["tech_then_short"]):
            a = _pick(rng, [I[lang][s] for s in TECH] + [P[lang][s] for s in TECH_PERSONA], used, cap)
            b = _pick(rng, [I[lang][s] for s in SHORT_INPUTS], used, cap + 2)
            if a and b:
                out.append((lang, "tech_then_short", [a, b], [False, False]))
        for _ in range(per_lang["topic_switch"]):
            a = _pick(rng, [P[lang][s] for s in TECH_PERSONA] + [H[lang][s] for s in UNKNOWN] + [I[lang]["arithmetic"]], used, cap)
            b = _pick(rng, warm + [P[lang][s] for s in TECH_PERSONA] + [I[lang]["arithmetic"]], used, cap)
            if a and b:
                out.append((lang, "topic_switch", [a, b], [False, False]))
        req, ack, back, back_ack = PLAIN[lang]
        for _ in range(per_lang["plain_session"]):
            first = (rng.choice(req), rng.choice(ack), "plain-ack")
            plain_pool = [plain_ok[(lang, s)] for s in ("plain", "exact", "technical", "cat_fact")] + [I[lang]["arithmetic"]]
            mids = [_pick(rng, plain_pool, used, cap + 4) for _ in range(rng.choice([1, 2]))]
            if not all(mids):
                continue
            turns, flags = [first] + mids, [True] * (1 + len(mids))
            if rng.random() < 0.4:
                turns.append((rng.choice(back), rng.choice(back_ack), "cat-back"))
                flags.append(False)
            out.append((lang, "plain_session", turns, flags))
        for _ in range(per_lang["warm_chain"]):
            n = rng.choice([2, 2, 3])
            turns = [_pick(rng, warm, used, cap) for _ in range(n)]
            if all(turns):
                out.append((lang, "warm_chain", turns, [False] * n))
    return out


def check(lang, kind, turns, flags):
    """None or the reason a conversation is rejected."""
    from ..checks import FORM_DEFECTS, check_reply, context_reasons, unprompted_identity_reasons
    from ..langs import detect_lang
    from ..outputmode import decat
    from ..persona import find_markers
    hist, seen_markers, prev_tech = [], Counter(), False
    for i, ((u, a, _), plain) in enumerate(zip(turns, flags)):
        if plain and a != decat(a, lang):
            return "plain_turn_has_cat_style"
        if plain and find_markers(a, lang):
            return "plain_turn_has_markers"
        if i:
            if unprompted_identity_reasons(u, a):
                return "unprompted_identity"
            if context_reasons(u, a, hist):
                return "context:" + context_reasons(u, a, hist)[0]
            if prev_tech and (_CODE.search(a) or set(re.findall(r"\d+", a)) - set(re.findall(r"\d+", u))):
                return "tech_carried_over"
        # Code and arithmetic replies were validated by their generator (compiled / executed /
        # computed); the prose checks do not apply to them.
        technical = bool(_CODE.search(a)) or not re.search(r"[^\W\d_]{2,}", a)
        got = detect_lang(a, lang) or lang
        if got[:2] != lang[:2] and not technical:
            return "reply_language"
        res = check_reply(u, a, kind="free", lang=None if technical else lang, finish_reason="stop")
        skip = {"echo"} | ({"language_mismatch", "mixed_script", "prompt_copy"} if technical else set())
        bad = sorted(set(res.reasons) & FORM_DEFECTS - skip)
        if bad:
            return "form:" + bad[0]
        for m, k, _ in find_markers(a, lang):
            if k != "emoticon" or m not in (":3",):
                seen_markers[m.lower()] += 1
        prev_tech = kind == "tech_then_short" and i == 0
        hist.append((u, a))
    if kind == "warm_chain" and any(v > 1 for v in seen_markers.values()):
        return "repeated_expression"
    return None


def plainify(lang, turns, flags):
    """Plain-session replies taken from the sets are made plain (the same text without cat style)."""
    from ..outputmode import decat
    return [(u, decat(a, lang) if f else a, g) for (u, a, g), f in zip(turns, flags)]


def build(seed=20261221):
    from ..evalguard import EvalGuard
    from ..langs import system_prompt
    src = load()
    guard = EvalGuard()
    rows, seen, stats = [], set(), Counter()
    for lang, kind, turns, flags in compose(src, seed):
        turns = plainify(lang, turns, flags)
        key = "␞".join(u + "␟" + a for u, a, _ in turns)
        if key in seen:
            stats["rejected:duplicate"] += 1
            continue
        seen.add(key)
        bad = check(lang, kind, turns, flags)
        if not bad:
            msgs = [{"role": r, "content": t} for u, a, _ in turns for r, t in (("user", u), ("assistant", a))]
            if guard.messages_reason(msgs):
                bad = "eval_overlap:" + guard.messages_reason(msgs)
        if bad:
            stats["rejected:" + bad] += 1
            continue
        group = "rel-" + hashlib.sha256(key.encode()).hexdigest()[:20]
        rows.append({"messages": msgs, "source": "rel-release", "group": group, "lang": lang, "context": None,
                     "category": "release", "situation": kind, "origin": "generated", "generator": GENERATOR,
                     "license": LICENSE, "checked": "release:form+context+identity+plain+eval",
                     "parents": [g for _, _, g in turns], "system": system_prompt(lang, "pi-ml")})
        stats[f"lang:{lang}"] += 1
        stats[f"kind:{kind}"] += 1
    stats["rows"] = len(rows)
    stats["turns"] = sum(len(r["messages"]) // 2 for r in rows)
    return rows, dict(sorted(stats.items()))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args(argv)
    rows, stats = build()
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    if a.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        OUT.with_suffix(".stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

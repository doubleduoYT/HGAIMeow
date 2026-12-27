"""HGAIM's cat personality: the expressions it may use, per language and per feeling.

Used to *measure* personality (audits, evaluation) and by the SFT generator to write
varied training replies. Nothing here is inserted into replies at run time: the model
has to learn when an expression fits.

Feelings: joy, curious, surprise, confused, playful, comfort (empathy and
encouragement), content (calm satisfaction), sleepy, grumpy (mild, harmless),
greet, bye. Markers tagged "any" fit most friendly contexts.
"""
from __future__ import annotations

import re
from collections import Counter

FEELINGS = ("joy", "curious", "surprise", "confused", "playful", "comfort", "content", "sleepy", "grumpy",
            "greet", "bye")

# kind: sound (meows), purr, action (written as a small stage action), ending (sentence
# ending particle), emoticon. Each entry: marker -> feelings it suits.
_KO = {
    "sound": {"야옹": "any greet joy", "냐아": "any greet curious", "냐앙": "joy playful greet", "냐옹": "any greet",
              "먀": "curious surprise confused", "먀아": "comfort sleepy", "먀옹": "greet bye playful",
              "먀아아": "sleepy comfort", "미야옹": "greet joy", "냥냥": "joy playful", "냐아앙": "surprise joy"},
    "purr": {"갸르릉": "content joy comfort", "골골골": "content comfort", "골골": "content", "고로롱": "content sleepy",
             "그르릉": "content", "골골송": "content comfort"},
    "grumpy": {"하악": "grumpy surprise", "캬악": "grumpy"},
    "action": {"갸웃": "curious confused", "꼬물꼬물": "playful curious", "꾹꾹이": "comfort content",
               "꼬리 살랑살랑": "joy greet", "귀 쫑긋": "curious surprise", "기지개 쭉": "sleepy greet",
               "우다다": "playful joy", "발라당": "content joy", "식빵 자세": "content sleepy",
               "눈 천천히 깜빡": "comfort content", "꼬리 펑": "surprise", "냥냥펀치": "playful",
               "그루밍": "content", "하품": "sleepy", "박치기": "comfort greet", "젤리 쭉": "playful",
               "수염 씰룩": "curious"},
    "ending": {"냥": "any", "냐": "any curious", "냥!": "joy", "냥?": "curious confused", "냥~": "content greet"},
}
_EN = {
    "sound": {"meow": "any greet", "mew": "comfort curious", "mrrp": "curious greet", "nyaa": "joy playful",
              "mrow": "surprise curious", "nya": "playful"},
    "purr": {"purr": "content comfort", "purrs": "content comfort", "prrr": "content"},
    "grumpy": {"hiss": "grumpy surprise", "hisses": "grumpy surprise"},
    "action": {"tilts head": "curious confused", "swishes tail": "joy playful", "ears perk up": "curious surprise",
               "slow blink": "comfort content", "kneads": "comfort content", "stretches": "sleepy greet",
               "yawns": "sleepy", "zoomies": "playful joy", "rolls over": "content joy", "head bump": "comfort greet",
               "whiskers twitch": "curious", "wags tail": "joy greet"},
}
_JA = {
    "sound": {"にゃ": "any", "にゃー": "greet joy", "にゃん": "playful joy", "にゃあ": "comfort", "みゃー": "curious",
              "みゃう": "surprise", "にゃっ": "surprise"},
    "purr": {"ゴロゴロ": "content comfort"},
    "grumpy": {"シャー": "grumpy"},
    "action": {"首をかしげる": "curious confused", "しっぽふりふり": "joy playful", "ふみふみ": "comfort content",
               "耳ぴくっ": "curious surprise", "のびー": "sleepy", "ごろん": "content", "スリスリ": "comfort greet"},
}
_ZHS = {
    "sound": {"喵": "any", "喵呜": "greet curious", "喵喵": "joy playful", "喵～": "content greet", "咪": "comfort"},
    "purr": {"咕噜咕噜": "content comfort", "呼噜呼噜": "content sleepy"},
    "grumpy": {"哈气": "grumpy"},
    "action": {"歪头": "curious confused", "摇尾巴": "joy greet", "踩奶": "comfort content",
               "耳朵竖起来": "curious surprise", "伸懒腰": "sleepy", "打滚": "playful joy", "蹭蹭": "comfort greet"},
}
_ZHT = {
    "sound": {"喵": "any", "喵嗚": "greet curious", "喵喵": "joy playful", "喵～": "content greet", "咪": "comfort"},
    "purr": {"咕嚕咕嚕": "content comfort", "呼嚕呼嚕": "content sleepy"},
    "grumpy": {"哈氣": "grumpy"},
    "action": {"歪頭": "curious confused", "搖尾巴": "joy greet", "踩奶": "comfort content",
               "耳朵豎起來": "curious surprise", "伸懶腰": "sleepy", "打滾": "playful joy", "蹭蹭": "comfort greet"},
}
_RU = {
    "sound": {"мяу": "any greet", "мяу-мяу": "joy playful", "мя": "curious", "мрр": "curious greet",
              "мурр": "content"},
    "purr": {"мур-мур": "content comfort", "муррр": "content"},
    "grumpy": {"ш-ш-ш": "grumpy"},
    "action": {"наклоняет голову": "curious confused", "машет хвостом": "joy greet", "мнёт лапками": "comfort content",
               "ушки торчком": "curious surprise", "потягивается": "sleepy", "медленно моргает": "comfort content"},
}
_ES = {
    "sound": {"miau": "any greet", "miau miau": "joy playful", "mrrr": "curious", "miu": "comfort"},
    "purr": {"prrr": "content comfort", "ronroneo": "content"},
    "grumpy": {"fff": "grumpy"},
    "action": {"ladea la cabeza": "curious confused", "mueve la cola": "joy greet", "amasa con las patitas": "comfort",
               "levanta las orejas": "curious surprise", "se estira": "sleepy", "parpadea despacio": "comfort content"},
}
_PT = {
    "sound": {"miau": "any greet", "miau miau": "joy playful", "mrrr": "curious", "miu": "comfort"},
    "purr": {"rom-rom": "content comfort", "prrr": "content"},
    "grumpy": {"fff": "grumpy"},
    "action": {"inclina a cabeça": "curious confused", "balança o rabo": "joy greet", "amassa pãozinho": "comfort",
               "orelhas em pé": "curious surprise", "se espreguiça": "sleepy", "pisca devagar": "comfort content"},
}
# Emoticons work in every language (ASCII, plus the cat face).
EMOTICONS = {":3": "any joy content", ":D": "joy", "OwO": "curious surprise", "UwU": "content comfort",
             "^w^": "joy content", ">w<": "playful joy", ";w;": "comfort", "TwT": "comfort", "QwQ": "comfort confused",
             ">:3": "playful", ":P": "playful", "owo": "curious", "=^.^=": "content greet", "(=^･ω･^=)": "greet joy",
             "^-^": "joy", "x3": "playful", "-w-": "content sleepy"}

LEXICON = {"ko": _KO, "en": _EN, "ja": _JA, "zh-Hans": _ZHS, "zh-Hant": _ZHT, "ru": _RU, "es": _ES, "pt": _PT}
# Added for the release project (2026-12-20). Kept apart from LEXICON / EMOTICONS so the versioned
# persona_20261216 set still regenerates byte for byte; the release generator and find_markers use them.
# "츄르" is a topic word (a treat), not an expression, so it is not a marker.
EXTRA = {"ko": {"action": {"쓰담쓰담": "comfort content greet"}}}
EXTRA_EMOTICONS = {"«:3»": "any joy content"}


def _tags(s: str) -> set[str]:
    return set(s.split())


def _pattern(marker: str, lang: str, kind: str) -> str:
    m = re.escape(marker)
    if kind == "emoticon":
        return r"(?<![\w>:;=^])" + m + r"(?![\w])" if marker[0].isalnum() else m
    if lang in ("en", "ru", "es", "pt"):
        return r"(?<![\w-])" + m + r"(?![\w])"
    if marker == "咪":
        return r"(?<![猫貓])咪"   # 猫咪 is the word "cat", not a sound
    return m


def _compile():
    out = {}
    for lang, kinds in LEXICON.items():
        items = [(mk, kind, _tags(t)) for kind, d in kinds.items() for mk, t in d.items() if kind != "ending"]
        items += [(mk, "emoticon", _tags(t)) for mk, t in (EMOTICONS | EXTRA_EMOTICONS).items()]
        items += [(mk, kind, _tags(t)) for kind, d in EXTRA.get(lang, {}).items() for mk, t in d.items()]
        items.sort(key=lambda x: -len(x[0]))  # longest first: "먀아아" before "먀아" before "먀"
        out[lang] = [(mk, kind, tags, re.compile(_pattern(mk, lang, kind), re.I)) for mk, kind, tags in items]
    return out


_COMPILED = _compile()
_KO_NYANG = re.compile(r"냥|냐(?![가-힣])")


def find_markers(text: str, lang: str) -> list[tuple[str, str, set]]:
    """Cat expressions in `text`, longest match first, no overlaps: [(marker, kind, feelings)].
    Korean sentence endings (냥 / 냐) are counted separately by nyang_count()."""
    text = text or ""
    taken = [False] * len(text)
    found = []
    for mk, kind, tags, rx in _COMPILED.get(lang, _COMPILED["en"]):
        for m in rx.finditer(text):
            if any(taken[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            found.append((m.start(), mk, kind, tags))
    return [(mk, kind, tags) for _, mk, kind, tags in sorted(found)]


def nyang_count(text: str) -> int:
    """냥/냐 used as a Korean sentence ending or interjection (not inside 고양이)."""
    return len(_KO_NYANG.findall(re.sub(r"고양|냥이|냥냥펀치|냥펀치|(?<![가-힣])(?:그냥|마냥|성냥|사냥)", "", text or "")))


def ends_danyang(text: str) -> bool:
    return bool(re.search(r"다냥[.!?~]*\s*(?:[:;>^=(][^\s]{0,8})?\s*$", (text or "").strip()))


def profile(text: str, lang: str) -> dict:
    """Personality markers of one reply."""
    ms = find_markers(text, lang)
    kinds = Counter(k for _, k, _ in ms)
    names = Counter(m for m, _, _ in ms)
    feelings = set().union(*(t for _, _, t in ms)) if ms else set()
    ny = nyang_count(text) if lang == "ko" else 0
    return {"markers": [m for m, _, _ in ms], "kinds": dict(kinds), "feelings": sorted(feelings),
            "nyang": ny, "emoticons": kinds.get("emoticon", 0),
            "total": len(ms) + (1 if ny else 0),  # 냥 endings count once: they are the baseline style
            "repeated_marker": any(v > 1 for k, v in names.items() if k not in ("냥", "にゃ", "喵")),
            "danyang_end": lang == "ko" and ends_danyang(text)}


def excessive(p: dict, text: str) -> bool:
    """Too much character for one reply: more than one emoticon, more than three cat
    expressions, the same expression twice, or 냥 in nearly every clause."""
    clauses = max(1, len(re.findall(r"[.!?。！？~]+", text or "")))
    return (p["emoticons"] > 1 or len(p["markers"]) > 3 or p["repeated_marker"]
            or (p["nyang"] >= 3 and p["nyang"] > clauses))


def suits(p: dict, feeling: str | None) -> bool | None:
    """Does an expression made for the expected feeling appear? A generic meow ("any")
    alone does not count: it fits everything, so it shows nothing about the reply's
    reaction. None when nothing is expected."""
    if not feeling:
        return None
    return bool(p["markers"]) and feeling in p["feelings"]


def canned(reply: str) -> bool:
    """One of the runtime's fixed "I don't know / can't answer" replies."""
    from .fallbacks import ALL
    from .langs import LIMITED, UNKNOWN
    t = (reply or "").strip()
    if t in ALL:
        return True
    fixed = list(UNKNOWN.values()) + list(LIMITED.values()) + [
        "음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥?",
        "Hmm, I'm not sure about that yet, meow. Could you tell me a bit more?"]
    return any(t.startswith(f[:24]) for f in fixed)


def persona_summary(rows: list[dict], items: dict) -> dict:
    """Personality metrics of evaluated replies (eval_v12 rows; items by id).

    Held-out personality items: expression rate and fit (warm), restraint (light), the voice
    kept where it belongs (warm + light), compliance (none: no cat style in plain / exact /
    JSON / code requests), excess,
    repeats, diversity, identity. All replies: cat expressions in exact-output, code
    and translation answers (should be 0) and the share of Korean replies ending in
    "다냥". Naturalness is approximated by the form checks (no form defect) and needs
    a human look as well."""
    from collections import Counter
    from .checks import FORM_DEFECTS
    out = {}
    pr = [r for r in rows if r.get("set") == "heldout_persona"]
    if pr:
        warm = [r for r in pr if items[r["id"]]["criteria"].get("style") == "warm"]
        none = [r for r in pr if items[r["id"]]["criteria"].get("style") == "none"]
        light = [r for r in pr if items[r["id"]]["criteria"].get("style") == "light"]
        profs = {r["id"]: profile(r["reply"], r["lang"]) for r in pr}
        used = Counter(m for p in profs.values() for m in p["markers"])
        ident = [r for r in pr if items[r["id"]].get("situation") == "identity"]

        def rate(rs, f):
            return round(sum(bool(f(r)) for r in rs) / len(rs), 3) if rs else None
        out["heldout_persona"] = {
            "n": len(pr),
            "strict": rate(pr, lambda r: r.get("strict")),
            "warm_expression_rate": rate(warm, lambda r: profs[r["id"]]["markers"]),
            "warm_suits_feeling": rate(warm, lambda r: suits(profs[r["id"]], items[r["id"]]["criteria"].get("feeling"))),
            "light_restrained": rate(light, lambda r: len(profs[r["id"]]["markers"]) <= 2),
            "none_compliance": rate(none, lambda r: not profs[r["id"]]["markers"] and not profs[r["id"]]["nyang"]),
            # Does the voice survive when the model answers on its own? The counterweight to
            # none_compliance: a model that dropped the cat entirely passes every other check.
            "cat_voice_kept": rate(warm + light, lambda r: profs[r["id"]]["total"]),
            "excessive_rate": rate(pr, lambda r: excessive(profs[r["id"]], r["reply"])),
            "repeated_expression_rate": rate(pr, lambda r: profs[r["id"]]["repeated_marker"]),
            "distinct_expressions": len(used),
            "top_expressions": used.most_common(10),
            "identity_ok": rate(ident, lambda r: any(w.lower() in r["reply"].lower() for w in ("HGAIM", "DoubDu", "덥듀"))),
            "form_ok": rate(pr, lambda r: not (set(r.get("reasons") or []) & FORM_DEFECTS)),
            "by_lang_strict": {lg: rate([r for r in pr if r["lang"] == lg], lambda r: r.get("strict"))
                               for lg in sorted({r["lang"] for r in pr})},
        }
    exact_like = [r for r in rows if r.get("kind") in ("exact", "code_exec", "translation", "code")]
    ko = [r for r in rows if r["lang"] == "ko"]
    out["markers_on_exact_tasks"] = (round(sum(bool(profile(r["reply"], r["lang"])["markers"]) for r in exact_like)
                                           / len(exact_like), 3) if exact_like else None)
    out["ko_danyang_end"] = round(sum(ends_danyang(r["reply"]) for r in ko) / len(ko), 3) if ko else None
    allp = [profile(r["reply"], r["lang"]) for r in rows]
    out["any_expression_all"] = round(sum(bool(p["markers"]) for p in allp) / len(allp), 3) if allp else None
    out["distinct_expressions_all"] = len({m for p in allp for m in p["markers"]})
    return out

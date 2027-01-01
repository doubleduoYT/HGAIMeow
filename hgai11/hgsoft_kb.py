"""HGSoft knowledge base at run time (Hybrid only; Raw and Guarded never use it).

Reads data/hgsoft_kb/facts.jsonl and pending.jsonl, the verified source shared with the SFT data and the
evaluation set (built by `python -m hgai11.gen.hgsoft_kb --write`). A fact is answered only when the question
is about it:

1. it names an entity of the knowledge base (the longest name wins: "HigraOSg" over "HigraOS");
2. it asks for information (a question form or a request to explain, in its language), or is the bare name;
3. it is not a task that only mentions the name: translation, code, a story or poem, a long pasted text.

Among the facts about one entity, the one whose training phrasings share the most words with the question is
chosen (the held-out evaluation phrasings are not in the file). An entity that is only pending gets "not
verified". Anything else returns None and the reply goes on as before.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
KB_DIR = BASE / "data" / "hgsoft_kb"

_ASK = {
    "ko": r"\?|뭐|무엇|무슨|누구|누가|언제|어디|어떻게|어떤|왜|몇|알려|설명|소개|정리|요약|차이|비교|맞(아|지|나)|이야\?|있어\?|돼\?|되나|나왔|했어|됐어|인가|일까|궁금",
    "en": r"\?|\b(what|who|when|where|how|why|which|whose|tell me|explain|describe|summar|compare|difference|is it|does it|did it|can i|list)\b",
    "ja": r"[?？]|何|誰|だれ|いつ|どこ|どう|なぜ|どんな|教えて|説明|紹介|まとめ|違い|比べ",
    "zh-Hans": r"[?？]|什么|谁|何时|什么时候|哪|怎么|怎样|为什么|多少|介绍|说明|说说|讲讲|总结|概括|区别|比较|吗",
    "zh-Hant": r"[?？]|什麼|誰|何時|什麼時候|哪|怎麼|怎樣|為什麼|多少|介紹|說明|說說|講講|總結|概括|區別|比較|嗎",
    "ru": r"\?|\b(что|кто|когда|где|как|почему|какой|какая|какие|сколько|чем|расскажи|объясни|опиши|сравни)",
    "es": r"[?¿]|\b(qu[eé]|qui[eé]n|cu[aá]ndo|d[oó]nde|c[oó]mo|por qu[eé]|cu[aá]l|cu[eé]ntame|explica|h[aá]blame|resume|compara|diferencia)\b",
    "pt": r"\?|\b(o que|quem|quando|onde|como|por que|qual|quais|me conte|explique|fale|resuma|compare|diferen[cç]a)\b",
}
# A task that only mentions a name: the model (or another route) answers, not the knowledge base.
_TASK = re.compile(
    r"번역|translat|翻訳|翻译|翻譯|перевед|перевод|traduc|traduz"
    r"|코드|함수|스크립트|프로그램\s*짜|\bcode\b|\bfunction\b|\bscript\b|python|javascript|コード|代码|代碼|\bкод|c[oó]digo"
    r"|이야기|소설|시\s*(써|지어)|동화|\bstory\b|\bpoem\b|物語|小説|故事|诗|詩|рассказ|стих|historia|poema|hist[oó]ria"
    r"|역할\s*극|role[- ]?play|ロールプレイ|角色扮演", re.I)
_FORMAL = re.compile(r"(요|니까|세요|십시오|습니다)\s*[?？.!]*\s*$")
# Latin letters with the Spanish and Portuguese accents in one class, so "Qué" stays one word (not "Qu" + "é").
_WORD = re.compile(r"[A-Za-z0-9áéíóúâêôãõçñüàÁÉÍÓÚÂÊÔÃÕÇÑÜÀ]+|[가-힣]+|[\u3040-\u30ff\u4e00-\u9fff]+|[а-яё]+", re.I)
_CJK = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")


@lru_cache(maxsize=1)
def _load():
    try:
        facts = [json.loads(l) for l in (KB_DIR / "facts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pending = [json.loads(l) for l in (KB_DIR / "pending.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    except (OSError, ValueError):
        return [], []
    entities = {}
    for f in facts:
        e = entities.setdefault(f["entity"], {"facts": [], "pending": None, "re": [re.compile(a, re.I) for a in f["aliases"]]})
        e["facts"].append(f)
    # A fact also answers for an entity its own training questions name ("C:U Mobile's server" -> HGCUServer):
    # it joins that entity's candidates, and the question's other words choose among them.
    for name, ent in entities.items():
        ids = {f["id"] for f in ent["facts"]}
        for f in facts:
            if f["id"] not in ids and any(r.search(ph) for phs in f["ask"].values() for ph in phs for r in ent["re"]):
                ent["facts"].append(f)
    for p in pending:
        if p.get("aliases"):
            entities.setdefault("pending:" + p["id"], {"facts": [], "pending": p,
                                                      "re": [re.compile(a, re.I) for a in p["aliases"]]})
    return list(entities.items()), facts


def enabled() -> bool:
    """HGAI_HGSOFT_KB=0 turns the lookup off (an operator switch, and the before/after comparison)."""
    import os
    return os.environ.get("HGAI_HGSOFT_KB", "1") != "0"


def available() -> bool:
    return enabled() and bool(_load()[0])


def _tokens(text: str) -> set:
    toks = []
    for t in _WORD.findall(text or ""):
        if _CJK.fullmatch(t):   # Japanese and Chinese: character pairs, and single Han characters
            toks += [t[i:i + 2] for i in range(len(t) - 1)] + re.findall(r"[\u4e00-\u9fff]", t)
        else:
            toks.append(t.lower())
    # Hangul words: also their first two syllables, so particles do not hide a match (버전은 / 버전이).
    return set(toks) | {t[:2] for t in toks if re.fullmatch(r"[가-힣]{3,}", t)}


# A known name that runs on into more name words ("HigraOS X Ultra", "HG Quantum") is another product, one
# the knowledge base does not have: such a question gets no knowledge-base answer.
_NAME_GOES_ON = re.compile(r"\s?([A-Z0-9][A-Za-z0-9+]*)")


@lru_cache(maxsize=1)
def _vocab() -> frozenset:
    docs, _ = _index()
    return frozenset(t for toks in docs.values() for t in toks)


def unknown_variant(q: str) -> bool:
    """q names a known entity followed by more name words that make another, unknown name."""
    q = q or ""
    ents = _load()[0]
    for _, ent in ents:
        for r in ent["re"]:
            for m in r.finditer(q):
                g = _NAME_GOES_ON.match(q, m.end())
                if not g or re.fullmatch(r"\d{1,4}|v?\d+(\.\d+)*[a-z]?|I|A", g.group(1)):
                    continue
                if len(g.group(1)) > 1 and g.group(1).lower() in _vocab():   # a word the facts use (PyGame, Pi)
                    continue
                # Not unknown when a longer known name covers the continuation (HG OS 2, HGAI Grow, ...).
                if any(o.match(q, m.start()) and o.match(q, m.start()).end() >= g.end() for _, e in ents for o in e["re"]):
                    continue
                return True
    return False


def entities_in(q: str) -> list:
    """(name, entry) for each entity named in q; a name inside a longer matched name is dropped."""
    spans = []
    for name, ent in _load()[0]:
        for r in ent["re"]:
            for m in r.finditer(q or ""):
                spans.append((m.start(), m.end(), name, ent))
    keep = [s for s in spans if not any(o is not s and o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0])
                                         for o in spans)]
    out, seen = [], set()
    for s in sorted(keep):
        if s[2] not in seen:
            seen.add(s[2])
            out.append((s[2], s[3], s[0], s[1]))
    return out


def asks_about(q: str, lang: str, found: list) -> bool:
    """q asks for information about the named entities (not a task that mentions them)."""
    t = (q or "").strip()
    if not t or len(t) > 160 or _TASK.search(t):
        return False
    rest = t
    for _, _, a, b in sorted(found, key=lambda x: -x[2]):
        rest = rest[:a] + rest[b:]
    if not re.sub(r"[\s?？!.。,~]+|(은|는|이|가|을|를|요|야|이야|란|이란)$", "", rest):
        return True  # the bare name
    pats = [_ASK.get(lang)] + ([_ASK["en"]] if lang != "en" else [])
    return any(p and re.search(p, t, re.I) for p in pats)


# Facts about an entity that has several are told apart by the question's words, weighted by how rare they
# are among all facts (IDF), against each fact's training phrasings, keys and text in every language. The
# entity's own name is left out. The best fact must cover MIN_SCORE of the question's weight and beat the
# runner-up by MARGIN, else the question is about something the knowledge base does not single out ("who
# developed HGAIM?" is not a question about HGAIM's parameters) and None is returned.
MIN_SCORE = 0.35
MARGIN = 1.3


def _strip(text, entry):
    for r in entry["re"]:
        text = r.sub(" ", text)
    return text


@lru_cache(maxsize=1)
def _index():
    import math
    _, facts = _load()
    docs = {}
    for f in facts:
        keys = [k for alt in f["keys"] for k in (alt if isinstance(alt, list) else [alt])]
        parts = [f["formal_ko"] or ""] + keys + list(f["text"].values())
        parts += [ph for phs in f["ask"].values() for ph in phs]
        docs[f["id"]] = _tokens(" ".join(parts))
    df = {}
    for toks in docs.values():
        for t in toks:
            df[t] = df.get(t, 0) + 1
    n = len(docs)
    return docs, {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}


# Words that ask rather than say what about: they do not choose a fact.
_REQ = re.compile(
    r"^(알려|알려줘|설명|설명해|요약|요약해|정리|정리해|소개|소개해|말해|말해줘|궁금|궁금해|줘|해줘|좀|대해|대해서|간단|간단히|자세|자세히"
    r"|tell|me|explain|describe|summari[sz]e|summary|brief|briefly|please|about|what|whats|how|which|who|is|are|the|a|an|of|does|do|s"
    r"|教え|えて|説明|まとめ|紹介|介绍|说明|說明|介紹|总结|總結|讲讲|講講|说说|說說"
    r"|расскажи|объясни|опиши|кратко|коротко|что|как|про|resum[ea]|resuma|explica|explique|describe|descreva|cu[eé]ntame|h[aá]blame"
    r"|fale|me|conte|sobre|qu[eé]|como|o|a|os|as|el|la|los|las|de|do|da|que|y|e"
    r"|얼마|얼마야|얼마나|얼마예|몇|몇개|언제|어디|어디서|누가|누구|왜|있어|있나|있나요|할|수|돼|되나|야|이야|해|하는|했어|나와|나왔어"
    r"|when|where|why|many|much|long|old|did|will|can|could|would|there|you|your|it|its|in|on|at|to|for|with|and|or"
    r"|いつ|どこ|いくら|いくつ|多少|几|幾|哪|哪里|哪裡|时候|時候|сколько|когда|где|почему|cu[aá]nto|cu[aá]ntos|cu[aá]ndo|d[oó]nde|por|para"
    r"|quanto|quantos|quando|onde|em|no|na"
    r"|뭐|뭐야|뭐예|뭐예요|뭐에|뭐에요|뭔데|뭔지|뭐지|무엇|무엇인|무엇인가|무엇인가요|이야|인가|인가요|란|이란|어떤|어떤거|어떤|건데|거야"
    r"|何|って|とは|は何|何で|なに|なの|什么|什麼|是什|是什么|是什麼|是|什|么|麼|吗|嗎|呢|的|это|такое|такой|es|é|is|it|this|that)$", re.I)


# Words of a short question that ask for a general description ("what kind of place", "what does it mean").
_GENERIC = re.compile(
    r"^(곳|곳이|곳이야|곳인|데|데야|회사|회사야|단체|단체야|뜻|뜻이|뜻이야|의미|정체|어떤곳|무슨뜻|팀|팀이"
    r"|place|kind|sort|thing|company|group|organi[sz]ation|team|mean|means|meaning|stand|stands|for|like"
    r"|ところ|どんな|どういう|会社|団体|意味|地方|公司|团体|團體|意思|什么样|什麼樣|样|樣"
    r"|место|компания|группа|значит|означает|lugar|empresa|grupo|significa|tipo|equipo|equipe)$", re.I)


def _best(entry, q, lang):
    facts = entry["facts"]
    if len(facts) == 1:
        return facts[0]
    docs, idf = _index()
    unseen = max(idf.values()) if idf else 1.0
    # A word of the question that no fact contains still counts against every fact (unseen weight).
    qt = [t for t in _tokens(_strip(q, entry)) if not _REQ.match(t) and (len(t) > 1 or re.match(r"[\u4e00-\u9fff]", t))]
    qt = [t for t in qt if idf.get(t, unseen) > 0.2]
    w = {t: idf.get(t, unseen) for t in qt}
    total = sum(w.values())
    primary = next((f for f in facts if f.get("primary") and f["entity"] == facts[0]["entity"]), None)
    if not total:
        return primary   # "What is X?" with nothing more: the entity's main description
    words = [t for t in qt if not (re.fullmatch(r"[가-힣]{2}", t) and any(u != t and u.startswith(t) for u in qt))
             and not re.fullmatch(r"[\u4e00-\u9fff]", t)]
    scored = sorted(((sum(w[t] for t in qt if t in docs[f["id"]]) / total, i) for i, f in enumerate(facts)), reverse=True)
    (s1, i1), (s2, _) = scored[0], scored[1]
    if s1 >= MIN_SCORE and s1 >= s2 * MARGIN:
        return facts[i1]
    # A release detail too close to call against its overview ("What effects does TextFX Unknown have?"): judged
    # again without the details, as before they were added; an entity left with one fact gets it.
    ids = {f["id"] for f in facts}
    rest = [(s, i) for s, i in scored if facts[i].get("detail_of") not in ids]
    if len(rest) < len(scored):
        if len(rest) == 1:
            return facts[rest[0][1]]
        (r1, j1), (r2, _) = rest[0], rest[1]
        if r1 >= MIN_SCORE and r1 >= r2 * MARGIN:
            return facts[j1]
    # A short question that points at no particular fact ("HG Company는 어떤 곳이야?"): the main description.
    # Anything longer is left to the other routes.
    if (primary is not None and s1 < MIN_SCORE and len(words) <= 2 and re.search(_ASK.get(lang) or _ASK["en"], q, re.I)
            and all(_GENERIC.match(t) or t in docs[primary["id"]] for t in words)):
        return primary
    return None


def _text(f, q, lang):
    if lang == "ko" and _FORMAL.search(q or "") and f.get("formal_ko"):
        return f["formal_ko"]
    return f["text"].get(lang) or f["text"]["en"]


def kb_answer(q: str, qlang: str, lang: str | None = None):
    """(fact ids, answer) for a question about HGSoft's verified knowledge; None otherwise.
    qlang: the question's language (question words); lang: the answer language."""
    lang = lang or qlang
    if not enabled():
        return None
    found = entities_in(q)
    if not found or not asks_about(q, qlang, found) or unknown_variant(q):
        return None
    if len(found) >= 2:
        # A fact written about both names (e.g. HigraOSe versus HigraOSg) answers a question naming both.
        (_, e1, _, _), (_, e2, _, _) = found[:2]
        for entry, other in ((e1, e2), (e2, e1)):
            for f in entry["facts"]:
                if any(r.search(ph) for ph in f["ask"].get(qlang) or f["ask"]["en"] for r in other["re"]):
                    return [f["id"]], _text(f, q, lang)
    parts, ids = [], []
    for name, entry, _, _ in found[:2]:
        if entry["pending"] is not None:
            parts.append(entry["pending"]["answer"].get(lang) or entry["pending"]["answer"]["en"])
            ids.append(entry["pending"]["id"])
            continue
        f = _best(entry, q, qlang)
        if f is None:
            return None
        parts.append(_text(f, q, lang) if len(found) == 1 else _first_sentence(_text(f, q, lang)))
        ids.append(f["id"])
    return ids, " ".join(parts)


def mentions(q: str) -> bool:
    """q names an entity of the knowledge base (whatever it asks)."""
    return bool(entities_in(q))


def _first_sentence(t: str) -> str:
    m = re.match(r"(.+?[.!?。！？])(\s|$)", t)
    return m.group(1) if m else t

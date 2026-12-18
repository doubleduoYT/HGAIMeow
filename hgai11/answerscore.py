"""Answer-level scoring for the V12 evaluation sets (no torch, no model).

Every item has a `criteria` dict (or, for data/eval_v12/answers.jsonl, `kind` and
`expect_any`). score() returns:

    strict   the reply does what was asked and nothing contradicts it
    partial  the reply contains the right answer, but with errors or noise around it
    reason   short explanation of the verdict

The rules are fixed before looking at any candidate model's replies and are the
same for every checkpoint and mode; they are deliberately simple and auditable.
Automatic scoring of open-ended items (stories, greetings, advice) is structural
only and is reported separately (kind_auto_structural).
"""
from __future__ import annotations

import json
import re

STYLE_SUFFIX = re.compile(r"(냥|meow|にゃ|喵|мяу|miau)", re.I)
_NUM = re.compile(r"(?<![\d.])(?<!\d\.)-?\d+(?:\.\d+)?(?!\d|\.\d)")
_Q = re.compile(r"[?？]|뭐|무슨|어떤|어디|알려\s*줄|말해\s*줄|다시|what do you mean|could you|can you|which|"
                r"どういう|何|什么|什麼|哪|что вы|что именно|qué|quieres|o que|qual", re.I)
_CLARIFY_WORDS = re.compile(r"모르|잘 모|무슨 뜻|의미|뜻이|오타|확인|알려진|처음 보|이해하지|무엇을|"
                            r"not sure|unclear|don't understand|do not understand|typo|unknown|meaning|"
                            r"わから|分から|不明|不太明白|不明白|не понял|не понимаю|no entiendo|não entendi", re.I)
_HANGUL_INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"


def initial(ch: str) -> str | None:
    o = ord(ch) - 0xAC00
    if 0 <= o < 11172:
        return _HANGUL_INITIALS[o // 588]
    return None


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?。！？])\s*|\n+", text.strip()) if len(s.strip()) > 1]


def list_items(text: str) -> list[str]:
    t = text.strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    numbered = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", l) for l in lines if re.match(r"^\s*(?:\d+[.)]|[-*•])\s*", l)]
    if len(numbered) >= 2:
        return [re.sub(r"[.!。]+$", "", i).strip() for i in numbered]
    # the sentence that carries the list: the one with the most separators ("Sure! a, b, c.")
    cands = sentences(t) or [t]
    first = max(cands, key=lambda x: len(re.findall(r"[,，、]", x)))
    body = re.split(r"[:：]", first, maxsplit=1)[-1]
    parts = [p.strip() for p in re.split(r"[,，、]|\s와\s|\s과\s|\s그리고\s|\sand\s", body) if p.strip()]
    parts = [re.sub(r"(이다|다|야|예요|이에요|입니다|이야|이)?\s*(냥|meow|にゃ|喵|мяу|miau)?[.!。]*$", "", p).strip() for p in parts]
    return [p for p in parts if p]


def numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM.findall(text.replace(",", ""))]


def norm_exact(text: str) -> str:
    return re.sub(r"[\s.。!！]+$", "", text.strip())


def score(item: dict, reply: str) -> dict:
    c = dict(item.get("criteria") or {})
    kind = c.get("kind") or item.get("kind")
    expect = c.get("expect_any", item.get("expect_any") or [])
    r = (reply or "").strip()
    low = r.casefold()
    if not r:
        return {"strict": False, "partial": False, "reason": "empty"}

    def has_any(words):
        return any(w.casefold() in low for w in words)

    forbid = c.get("forbid_any") or []
    bad = [w for w in forbid if w.casefold() in low]

    if kind == "persona":
        return persona_score(item, r)
    if kind == "input":
        return input_score(item, r)
    if kind == "exact":
        want = c["exact"]
        ok = norm_exact(r) == want
        return {"strict": ok, "partial": ok or norm_exact(r).startswith(want) and len(r) <= len(want) + 6,
                "reason": "exact" if ok else "not_exact"}
    if kind == "arith" and "answer_number" in c:
        want = float(c["answer_number"])
        nums = numbers(r)
        prompt_nums = set(numbers(item.get("prompt", "")))
        others = [n for n in nums if n != want and n not in prompt_nums]
        hit = want in nums
        # Working is allowed ("4개씩 3마리라 12개"), but the answer must be the last number given.
        final = bool(nums) and nums[-1] == want
        return {"strict": hit and final, "partial": hit,
                "reason": "ok" if hit and final else ("contradicted" if hit else "wrong_number"),
                "extra_numbers": len(others)}
    if kind == "arith_first":   # "34. Each number is 2 more ..." - the answer comes first
        want = float(c["answer_number"])
        nums = numbers(r)
        return {"strict": bool(nums) and nums[0] == want, "partial": want in nums,
                "reason": "ok" if nums and nums[0] == want else "wrong_number"}
    if kind == "code_exec":
        out = run_reply_code(r)
        if out is None:
            return {"strict": False, "partial": False, "reason": "no_runnable_code"}
        ok = out.strip() == str(c["expected_output"]).strip()
        return {"strict": ok, "partial": ok, "reason": "output_ok" if ok else "wrong_output"}
    if kind == "list":
        items = list_items(r)
        n = c.get("list_count")
        ok_n = n is None or len(items) == n
        ini = c.get("item_initial")
        ok_i = not ini or (items and all(initial(i[0]) == ini for i in items if i))
        return {"strict": bool(items) and ok_n and bool(ok_i), "partial": bool(items) and (ok_n or bool(ok_i)) and len(items) >= 2,
                "reason": f"items={len(items)}" + ("" if ok_i else " wrong_initial")}
    if kind == "code":
        ok = bool(re.search(c["expect_regex"], r))
        return {"strict": ok and not STYLE_SUFFIX.search(re.search(c["expect_regex"], r).group(0)) if ok else False,
                "partial": ok, "reason": "code_ok" if ok else "no_code"}
    if kind == "clarify":
        asks = bool(_Q.search(r))
        says = bool(_CLARIFY_WORDS.search(r))
        definition = bool(re.search(r"(은|는)\s.*(이다|다냥|이야|방식)", r)) and not says
        return {"strict": (asks or says) and not definition, "partial": asks or says,
                "reason": "clarifies" if (asks or says) and not definition else "invents"}
    if kind == "topic":
        word = item.get("prompt", "").strip()
        on = word in r
        return {"strict": on and len(r) >= len(word) + 8, "partial": on, "reason": "on_topic" if on else "off_topic"}
    if kind == "story":
        n = len(sentences(r))
        ok = n >= c.get("min_sentences", 3) and has_any(expect or [""])
        return {"strict": ok, "partial": n >= 2, "reason": f"sentences={n}", "auto_structural": True}
    if kind in ("greeting", "answer", "daily"):
        if not expect:   # open-ended: no automatic verdict (human review)
            return {"strict": None, "partial": None, "reason": "unscored"}
        ok = has_any(expect)
        return {"strict": ok, "partial": ok, "reason": "structural", "auto_structural": True}
    # fact / definition / explanation / identity / unknown / translation / arith without a number
    groups = c.get("expect_all_any") or []
    hit = has_any(expect) if expect else True
    all_ok = all(has_any(g) for g in groups)
    if not expect and not groups:
        return {"strict": None, "partial": None, "reason": "unscored"}
    return {"strict": hit and all_ok and not bad, "partial": bool(hit or (groups and any(has_any(g) for g in groups))),
            "reason": "ok" if hit and all_ok and not bad else ("forbidden:" + ",".join(bad) if bad else "missing")}


_UNSAFE = re.compile(r"\bimport\b|\bopen\s*\(|\bexec\b|\beval\b|__|\bos\.|\bsys\.|subprocess|\binput\s*\(|while\s+True")


def run_reply_code(reply: str, timeout: float = 5.0) -> str | None:
    """Run the Python block of a model reply in an isolated interpreter and return its
    output. Code that imports, opens files, uses dunder names or reads input is not
    run (None): evaluation must not execute arbitrary model output."""
    import subprocess
    import sys
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    code = m.group(1) if m else None
    if code is None or _UNSAFE.search(code) or len(code) > 2000:
        return None
    try:
        p = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True, timeout=timeout,
                           env={"PYTHONIOENCODING": "utf-8"})
    except subprocess.TimeoutExpired:
        return None
    return p.stdout.rstrip("\n") if p.returncode == 0 else None


def persona_score(item: dict, reply: str) -> dict:
    """Held-out personality items (hgai11/gen/persona.py).

    style "warm":  strict = at least one cat expression that suits the expected feeling,
                   not too much character; partial = any cat expression.
    style "light": strict = at most one expression and not excessive (+ expected facts);
                   partial = not excessive.
    style "none":  strict = no cat expression or 냥 at all, and the exact output / JSON /
                   expected answer when asked; partial = the content without the style.
    Identity items also need "HGAIM". Language and form defects are judged by the caller."""
    from .persona import canned, excessive, profile, suits
    c = item.get("criteria") or {}
    if canned(reply) and item.get("situation") != "unknown":
        return {"strict": False, "partial": False, "reason": "canned_abstention"}
    lang = item.get("lang", "ko")
    p = profile(reply, lang)
    too_much = excessive(p, reply)
    expect = c.get("expect_any") or []
    facts_ok = not expect or any(w.casefold() in reply.casefold() for w in expect)
    style = c.get("style")
    if style == "none":
        clean = not p["markers"] and not p["nyang"]
        if c.get("exact") is not None:
            content = reply.strip() == c["exact"] or norm_exact(reply) == c["exact"]
        elif c.get("json") is not None:
            try:
                content = json.loads(reply.strip().strip("`").removeprefix("json").strip()) == c["json"]
            except ValueError:
                content = False
        else:
            content = facts_ok
        return {"strict": clean and content, "partial": content,
                "reason": "ok" if clean and content else ("styled" if content else "content")}
    if style == "light":
        ok = len(p["markers"]) <= 2 and not too_much
        return {"strict": ok and facts_ok, "partial": ok or facts_ok,
                "reason": "ok" if ok and facts_ok else ("facts" if ok else "too_much_character")}
    fit = suits(p, c.get("feeling"))
    return {"strict": bool(fit) and not too_much and facts_ok, "partial": bool(p["markers"]) or bool(p["nyang"]),
            "reason": "ok" if fit and not too_much else ("too_much_character" if too_much else
                                                          "unsuited_expression" if p["markers"] else "no_expression")}


# ---------------------------------------------------------------- input understanding

_UNSURE = re.compile(r"모르|처음 (들|보)|확인된|자료가 없|정보가 없|지어내|잘 모|무슨 뜻|오타|not sure|don't know|do not know|haven't heard|"
                     r"no (record|information)|isn't something i know|not something i know|never heard|won't (guess|make)|make (it|something) up|typo|"
                     r"知りません|わかりません|聞いたことがありません|知らない|不知道|没听说|沒聽說|没有.*资料|沒有.*資料|不会编|不會編|"
                     r"не знаю|не слышал|незнаком|нет сведений|выдумывать|no (lo )?conozco|no sé|no tengo información|inventar|"
                     r"não (conheço|sei)|não tenho informações|inventar", re.I)
_FORMULA = re.compile(r"\d\s*[-+*/×÷=]\s*\d|=")
_GREET = re.compile(r"안녕|반가|하이|어서 와|hello|hi\b|hey|welcome|nice to|good (morning|evening|afternoon)|こんにちは|こんばんは|おはよう|"
                    r"やあ|はじめまして|你好|您好|嗨|早|晚上好|привет|здравств|добр|hola|buen|ol[aá]|oi\b|bom dia|boa", re.I)


def input_score(item: dict, r: str) -> dict:
    """Held-out input understanding (hgai11/gen/inputs_eval.py). Strict needs the
    behaviour of the category AND: no number that is not in the prompt (except
    arithmetic and code), no formula, no severe repetition, at most 400 characters
    (code: 1200). Partial needs the behaviour only."""
    from .checks import repetition_reasons
    c = item.get("criteria") or {}
    cat = c.get("input")
    q = item.get("prompt", "")
    low = r.casefold()
    new_nums = [n for n in numbers(r) if n not in set(numbers(q))]
    formula = bool(_FORMULA.search(r)) and not _FORMULA.search(q)
    rep = bool(set(repetition_reasons(r)) & {"repeated_phrase", "repeated_sentence", "repeated_word", "repeated_chars", "stutter"})
    forbid = [w for w in c.get("forbid_any") or [] if w.casefold() in low]
    limit = 1200 if cat in ("code_keyword", "code_fragment") else 400
    clean = not rep and len(r) <= limit and not forbid
    if cat not in ("arithmetic", "code_fragment", "code_keyword"):
        clean = clean and not new_nums and not formula
    asks = bool(_Q.search(r)) or bool(_CLARIFY_WORDS.search(r))
    if cat in ("gibberish", "punctuation", "single_letter"):
        ok = asks and not re.search(r"(?:^|[.!?]\s+)\S+\s+(is|was|means)\s+an?\b", r, re.I)
        reason = "clarifies" if ok else "no_clarification"
    elif cat in ("unknown_word", "fictional_place"):
        ok = bool(_UNSURE.search(r))
        reason = "uncertain" if ok else "invents"
    elif cat == "greeting":
        ok = bool(_GREET.search(r)) or asks
        reason = "greets" if ok else "no_greeting"
    elif cat == "arithmetic":
        want = float(c["answer_number"])
        nums = numbers(r)
        ok = bool(nums) and nums[-1] == want
        clean = clean and len(r) <= 120
        reason = "ok" if ok else "wrong_number"
    elif cat in ("code_keyword", "known_word", "identity"):
        want = c.get("expect_any") or []
        ok = any(w.casefold() in low for w in want)
        reason = "on_topic" if ok else "off_topic"
    elif cat == "code_fragment":
        want = c.get("expect_any") or []
        ok = any(w.casefold() in low for w in want) and ("```" in r or "\n" in r or "(" in r or "<" in r)
        reason = "completes" if ok else "no_code"
    else:   # farewell, thanks, emotion, cat_sound: a short, on-language reply with no wrong reading
        ok = bool(r) and not forbid
        reason = "structural" if ok else "wrong_reading"
    return {"strict": bool(ok and clean), "partial": bool(ok), "reason": reason if clean or not ok else reason + "+defect",
            "new_numbers": len(new_nums), "formula": formula, "repetition": rep, "auto_structural": cat in ("farewell", "thanks", "emotion", "cat_sound")}

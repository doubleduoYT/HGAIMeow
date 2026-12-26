"""Korean 냥체 for training replies: every ordinary reply speaks it at least once.

`common.ko_cat` only touches the very end of a reply and gives up on questions and polite
endings, so many Korean replies stayed plain. `ko_nyang` picks a sentence that can carry the
ending and conjugates it the way the project's own dialogues do:

    서울이야.  -> 서울이다냥.        처음 들어 봐.   -> 처음 들어 봐냥.
    모르겠어.  -> 모르겠다냥.        오늘 뭐 했어?   -> 오늘 뭐 했어냥?
    쉬세요.    -> 쉬세요냥.          (polite replies stay polite)

One sentence is enough, two in a longer reply: 냥 in every sentence is what a small model
turns into loops. Code, lists, values and nouns are never touched.
"""
from __future__ import annotations

import re

from ..outputmode import exact_kind, plain_request
from ..persona import excessive, find_markers, nyang_count, profile

# A sentence: text, its closing punctuation (with a closing quote or bracket excluded), a boundary.
_SENT = re.compile(r"([^.!?~…\n]*[가-힣])([.!?~…]*)(?=\s|$)")
# Words that merely end like a predicate: "캐나다.", "강아지.", "과자.", "한국어.", "러시아."
_NOUN = re.compile(r"(?:캐나다|바다|판다|소다|수다|우간다|르완다|강아지|돼지|편지|아버지|반지|가지|까지|휴지|"
                   r"[가-힣]?자(?<=의자|과자|피자|상자|사자|모자|여자|남자|숫자|글자|한자|문자|기자|환자|저자|혼자|각자|감자)|"
                   r"가게|무게|동네|(?:국|본|영|언|단|용|문|시|검색|아랍|독일|인도)어|(?:시|리|니|비|코|디|피|키)아|"
                   r"올해|새해|이해|오해|(?:^|\s)(?:분야|시야)|들판)$")
_NOT_NOUN = re.compile(r"(?:아니|이)야$|[았었했겠있없]어$")
_INTERJECTION = {"와", "우와", "아", "어", "야", "그래", "응", "어머", "아아", "자", "그치", "글쎄", "뭐", "왜", "저런", "안녕",
                 "네", "아니", "에구", "헤헤", "오"}
_STATEMENT = re.compile(r"(?:다|야|어|아|지|해|게|네|걸|줘|자|래|돼|봐|와|워|려|져|셔|켜|여|꿔|뻐|라|마|거든|니까|는데|[세해어아예에네게지]요|요|니다)$")
_QUESTION = re.compile(r"(?:어|아|야|래|까|지|해|돼|가|나|워|봐|줘|려|져|와|때|요|데)$")
# Requests for a neutral answer that outputmode.plain_request (a tone switch) does not cover.
_PLAIN_ASK = re.compile(r"(?:냥|고양이|야옹)[^.?!]{0,12}(?:없이|말고|빼고|붙이지|쓰지|하지|빼 줘|빼줘|그만)|이모티콘 없이|격식|"
                        r"담백하게|평범하게|따옴표 없이|띄어쓰기 없이|(?:만|라고)\s*(?:다시\s*)?(?:[가-힣]+로\s*)?(?:써|적어|출력|답해|말해)")
_NO_VOICE = {"arithmetic", "arith_steps", "math", "mathcode", "translation", "lexicon", "code", "science"}
_FORMAT_CHECKED = {"exact", "list", "code_exec", "translation", "arith", "arith_first"}
_BLOCK = re.compile(r"```|`|^\s*(?:[-*•]|\d+[.)])\s", re.M)


def _statement(body: str) -> str | None:
    if body.endswith("거야"):
        return body[:-1] + "다냥"
    if body.endswith(("이야", "아니야")):
        return body[:-1] + "다냥"
    if body.endswith("야"):
        # 파리야 -> 파리다냥 (copula), but 가야/해야/봐야/어야 are not
        return body + "냥" if re.search(r"[가해봐어아]야$", body) else body[:-1] + "다냥"
    if body.endswith("어") and len(body) > 1 and "가" <= body[-2] <= "힣" and (ord(body[-2]) - 0xAC00) % 28 in (18, 20):
        return body[:-1] + "다냥"          # 있어/없어/했어/모르겠어 -> 있다냥/없다냥/했다냥/모르겠다냥
    if body.endswith("좋아"):
        return body[:-1] + "다냥"
    return body + "냥"


def _convert(body: str, punct: str) -> str | None:
    """The sentence with its 냥 ending, or None when it cannot carry one."""
    words = body.split()
    last = words[-1]
    bare = re.sub(r"[^가-힣]", "", last)
    if len(words) == 1 and (bare in _INTERJECTION and not re.search(r"\d", last)
                            or bare.endswith("야") and not re.search(r"\d|이야$", last)):   # "우와!", "친구야!"
        return None
    if _NOUN.search(bare) and not _NOT_NOUN.search(bare):
        return None
    if "," in body and all(len(x.split()) <= 1 for x in body.split(",")):
        return None                                      # a list: "수박, 키위, 복숭아"
    if body.count("(") != body.count(")") or body.count('"') % 2 or body.count("'") % 2:
        return None                                      # inside a quotation or an action
    if any(last.strip("~!?.") .endswith(m) for m, k, _ in find_markers(last, "ko") if k != "emoticon"):
        return None                                      # "먀아", "골골송": already a cat sound
    if "?" in punct:
        return body + "냥" if _QUESTION.search(body) else None
    return _statement(body) if _STATEMENT.search(body) else None


def ko_nyang(text: str, second: bool = False) -> str:
    """`text` with 냥 on its last sentence that can carry it (a statement before a question);
    `second`: also on an earlier one when the reply has three sentences or more."""
    if not text or nyang_count(text) or _BLOCK.search(text):
        return text
    sents = [m for m in _SENT.finditer(text) if m.group(1).strip()]
    ok = [(m, new) for m in sents if (new := _convert(m.group(1), m.group(2))) is not None]
    if not ok:
        return text
    statements = [x for x in ok if "?" not in x[0].group(2)]
    chosen = [(statements or ok)[-1]]
    if second and len(sents) >= 3:
        rest = [x for x in ok if x[0].start() < chosen[0][0].start()]
        chosen += rest[:1]
    out = text
    for m, new in sorted(chosen, key=lambda x: -x[0].start()):
        out = out[:m.start(1)] + new + out[m.end(1):]
    return text if excessive(profile(out, "ko"), out) else out


def plain_asked(q: str) -> bool:
    return bool(exact_kind(q) or plain_request(q) or _PLAIN_ASK.search(q or ""))


def row_eligible(r: dict) -> bool:
    """May the replies of this Korean row speak 냥체? Calculations, translations, code and
    answers scored on their exact form may not."""
    if r.get("lang", "ko") != "ko" or r.get("reply_lang") not in (None, "ko"):
        return False
    src = str(r.get("source", ""))
    if src.removeprefix("external-") in _NO_VOICE or src in ("v12-math", "rel-arith-steps"):
        return False
    return r.get("category") not in _NO_VOICE and r.get("checked") not in _FORMAT_CHECKED


def eligible_turns(r: dict):
    """Indices of the assistant turns that should speak 냥체. A plain tone the user asked for
    holds until the end of the dialogue or until the cat voice is asked back."""
    if not row_eligible(r):
        return
    plain = False
    q = ""
    for i, m in enumerate(r["messages"]):
        if m["role"] == "user":
            q = m["content"]
            p = plain_request(q)
            if p is not None or re.search(r"(?:지금|이제|앞으)(?:부터|로)?[^.?!]*담백하게", q):
                plain = p is not False
        elif re.search(r"[가-힣]", m["content"]) and not plain and not plain_asked(q) and not _BLOCK.search(m["content"]):
            if re.search(r"고양이 말투 없이|평범하게 말할게", m["content"]):
                plain = True
                continue
            yield i


def apply(rows, rng, second_rate: float = 0.5, blocked=None) -> int:
    """냥체 on every eligible Korean reply, in place; returns how many changed. `blocked(text)`
    is true for a text that must not enter training: "10이야." restyled can become word for word
    a protected evaluation answer, and such a reply keeps its original form."""
    changed = 0
    for r in rows:
        for i in list(eligible_turns(r)):
            m = r["messages"][i]
            new = ko_nyang(m["content"], second=rng.random() < second_rate)
            if new != m["content"] and not (blocked and blocked(new)):
                m["content"] = new
                changed += 1
    return changed


def share(rows) -> dict:
    n = v = pn = pv = 0
    for r in rows:
        if r.get("lang", "ko") != "ko":
            continue
        el = set(eligible_turns(r))
        for i, m in enumerate(r["messages"]):
            if m["role"] != "assistant" or not re.search(r"[가-힣]", m["content"]):
                continue
            has = nyang_count(m["content"]) > 0
            if i in el:
                n, v = n + 1, v + has
            else:
                pn, pv = pn + 1, pv + has
    return {"eligible": n, "eligible_nyang": round(v / n, 4) if n else None,
            "exempt": pn, "exempt_nyang": round(pv / pn, 4) if pn else None}

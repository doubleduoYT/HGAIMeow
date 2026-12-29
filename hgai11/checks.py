"""Lightweight reply checks (no model, no torch): relevance, repetition,
abnormal sentences and unsupported claims.

The neural reply is shown only if every check passes; otherwise the runtime
falls back to the v10 engine. Each failed check adds a short reason code so
traces and reports show *why* a reply was rejected.

Calibrated on the GitHub run 1-3 question reports (see test_v11_checks.py):
e.g. "태양계에서 가장 큰 행성은?" -> "속상하겠다냥..." (unrelated comfort),
"잠이은 꿈 준비 중 골라라냥" (broken particles), TCP/UDP answers that repeat
the same clause, "I runn't in my reference system" (malformed English).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_SALIENT = re.compile(r"[A-Za-z][A-Za-z0-9:'!.\-]{1,}|\d+(?:\.\d+)?")
# Persona/style words the model may always use.
# Identity facts (hgai11/identity.py) are not invented names; an unprompted self-introduction
# is reported separately (unprompted_identity).
ALLOWED_NAMES = {"meow", "hgai", "hg", "company", "ai", "ok", "owo", "ㅋㅋ", "hgaim", "hgsoft", "doubdu", "doubleduo"}
_KO_STOP = {"다냥", "이다", "있다", "한다", "된다", "그리", "그런", "이런", "하는", "하고", "있는", "없다", "같은",
            "같다", "너무", "조금", "오늘", "지금", "그냥", "정말", "진짜", "나는", "너는", "내가", "네가", "우리",
            "그건", "이건", "뭐야", "뭐가", "어떤", "어떻", "어디", "누구", "언제", "얼마", "알려", "설명", "쉽게",
            "해줘", "해봐", "있어", "없어", "좋아", "이야", "거야", "건데", "는데", "할까", "하면", "좋을", "좋다"}

INTENTS = {
    "sad": r"힘들|우울|슬퍼|슬프|속상|망했|망한|망쳤|짜증|외로|지쳤|지친|싸웠|싸움|눈물|울었|울고|아파|아프|걱정|불안|무서|"
           r"스트레스|자책|위로|토닥|괜찮아질|마음이 흐린|내가 여기 있|곁에 있|무슨 일인지|\brough\b|\bsad\b|\bupset\b|\blonely\b|\bdepress|\bworried\b|\bstress",
    "happy": r"칭찬|기뻐|기쁘|기쁜|신나|합격|축하|성공|이겼|잘했|뿌듯|\bhappy\b|\bcongrat|\bproud\b|\bpassed\b",
    "sleep": r"잠이|잠을|잠 |자야|잘 자|자고|불면|졸려|졸리|꿈|\bsleep|\bdream|\bbed\b|good night",
    "health": r"약사|의사|병원|증상|진료|약을|\bdoctor\b|\bmedicine\b",
    "food": r"배고|배불|밥|먹|간식|치킨|라면|요리|\bhungry\b|\bfood\b|\beat\b|\bdinner\b|\blunch\b",
    "greet": r"안녕|반가|좋은 아침|하이|\bhello\b|\bhi\b|\bhey\b|good morning",
    "play": r"심심|놀자|놀까|놀아|게임 추천|뭐 하고 놀|\bbored\b|\bplay\b",
    "identity": r"너는 누구|넌 누구|너 누구|누가 (?:너|널)|널 만든|너를 만든|(?:너|널|너를) 누가 만들|만든 사람|개발자|정체|다른 ai|너 ai|\bwho are you\b|\byour name\b|"
                r"\bwho made you\b|\bwho (?:created|developed|built) you\b|나는 hgai|hg company|덥듀가 만든|고양이 ai|i am hgai|i'm hgai",
    "thanks": r"고마|감사|\bthank",
}
_INTENT_RE = {k: re.compile(v, re.I) for k, v in INTENTS.items()}
# Info-seeking questions need evidence; without it the reply is a guess.
INFO_Q = re.compile(r"뭐야|뭔가요|무엇|뭘까|뭐지|뭐가 달라|차이|어디|누구|언제|몇\s*(?:도|살|개|명|년|시|번|층|kg|km)|얼마|"
                    r"왜\s|어떻게|어떤 (?:일|게임|언어|뜻)|설명해|알려줘|뜻이|의미|정의|수도|가장 큰|가장 높은|"
                    r"\bwhat\b|\bwho\b|\bwhere\b|\bwhen\b|\bwhy\b|\bhow (?:many|much|old|does|do|is)\b|\bwhich\b|\bexplain\b", re.I)
SOCIAL_INFO_OK = re.compile(r"너는 누구|넌 누구|누가 너|기분 어때|뭐 하고 놀|뭐 하면 좋을|어떻게 지내|하면 좋을까|어떻게 (?:하면|해야|시작)|"
                            r"추천|방법|팁|how are you|any tips|how (?:should|can) i", re.I)
# Strong topics: a reply that brings one up unprompted is off-topic ("속상하겠다냥" to a science question).
STRONG = {"sad", "happy", "sleep", "food", "health"}
EMOTICON = re.compile(r"[:;]-?[3DPpwW]\b|[-^>;][wWoO][-^<;]|OwO|UwU|:3|ㅠㅠ|ㅜㅜ")
ABSTAIN = re.compile(r"근거가 없|확인할 수 없|확인해 줄 수 없|자료에 없|모르겠|지어내지 않|알 수 없|not sure|don't have|"
                     r"won't guess|can't confirm|no verified", re.I)
_EN_NT_OK = {"do", "does", "did", "is", "are", "was", "were", "ca", "could", "would", "should", "have", "has", "had",
             "wo", "ai", "must", "need", "might", "do", "don", "doesn", "isn", "aren", "wasn", "weren", "haven",
             "hasn", "hadn", "couldn", "wouldn", "shouldn", "won", "can"}
# A particle stacked on a particle ("잠이은", "나는을"); needs a syllable before it ("가을" is a word).
_PARTICLE_STACK = re.compile(r"(?<=[가-힣])(?:이|가|는|를|도|의)(?:은|을)(?=[\s.,!?~냥]|$)")
_JAMO = re.compile(r"(?<![ㅋㅎㅠㅜ])[ㄱ-ㅎㅏ-ㅣ](?![ㅋㅎㅠㅜ])")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=냥)\s+|(?<=meow)[,.]?\s+")


def salient(text: str, casual_numbers: bool = False) -> set[str]:
    """Latin names and numbers. casual_numbers drops small numbers without a
    factual unit ("5분만 해보자") that are not claims."""
    text = EMOTICON.sub(" ", text)
    out = set()
    for m in _SALIENT.finditer(text):
        tok = m.group(0).strip(".:!-'").lower()
        if casual_numbers and tok.replace(".", "").isdigit() and float(tok) < 100 \
                and not re.match(r"\s*(?:년|원|달러|%|명|만|억|km|kg|도|위)", text[m.end():]):
            continue
        out.add(tok)
    return out - {""} - ALLOWED_NAMES


def ko_stems(text: str) -> set[str]:
    """Two-syllable stems of Korean words: robust to particles and endings."""
    return {w[:2] for w in re.findall(r"[가-힣]{2,}", text)} - _KO_STOP


def en_words(text: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "to", "of", "and", "you", "your", "me", "my", "i", "it", "in", "on", "for",
            "do", "what", "who", "how", "why", "when", "where", "that", "this", "with", "be", "can", "meow", "was"}
    return {w for w in re.findall(r"[a-z]{3,}", text.lower())} - stop


def intents(text: str) -> set[str]:
    return {k for k, r in _INTENT_RE.items() if r.search(text)}


def is_info_question(q: str) -> bool:
    return bool(INFO_Q.search(q)) and not SOCIAL_INFO_OK.search(q)


def _norm(s: str) -> str:
    return re.sub(r"[\s.,!?~:;()'\"\-]+|냥|meow", "", s.lower())


@dataclass
class CheckResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)

    def __bool__(self):
        return self.ok


# Cat sounds that are naturally doubled ("miau miau", "rom-rom", "мур-мур"). Only these
# words are exempt from the stutter / dominant-word checks.
CAT_SOUND_WORDS = frozenset({"meow", "mew", "mrrp", "mrow", "nya", "nyaa", "purr", "prrr", "miau", "miu", "mrrr",
                             "rom", "мяу", "мур", "мурр", "мрр", "мя"})


# Spellings of one name written side by side ("덥듀(DoubDu, Doubleduo)") are not a restarted word.
NAME_ALIASES = (frozenset({"doubdu", "doubleduo"}),)


def _aliases(a: str, b: str) -> bool:
    a, b = re.sub(r"\W", "", a.lower()), re.sub(r"\W", "", b.lower())
    return a != b and any(a in g and b in g for g in NAME_ALIASES)


def _dominant_unit(text: str) -> bool:
    """One word (or, in CJK text, one character) makes up most of the reply:
    "猫は猫の猫で猫が猫を…", "the cat the cat cat"."""
    # Reduplicated words are ordinary CJK ("好好睡", "慢慢来", "ゆっくり"): count a doubled
    # character once. Longer runs ("猫猫猫猫") still count as repeats.
    text = re.sub(r"([\u3400-\u9fff])\1(?!\1)", r"\1", text)
    cjk = re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]", text)
    if len(cjk) >= 8:
        from collections import Counter
        content = Counter(c for c in cjk if c not in _CJK_FUNCTION)
        top = content.most_common(2)
        if top and top[0][1] / len(cjk) > 0.25:
            return True
        # two words taking turns ("猫は猫の猫を話して、猫に話すように話す")
        if len(cjk) >= 12 and len(top) == 2 and top[1][1] >= 3 and (top[0][1] + top[1][1]) / len(cjk) > 0.3:
            return True
        # the same two-character word over and over ("答案:答案:答案…")
        runs = re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]+", text)
        bigrams = Counter(r[i:i + 2] for r in runs for i in range(len(r) - 1))
        if bigrams:
            bg, m = bigrams.most_common(1)[0]
            if m >= 4 and 2 * m / len(cjk) > 0.2:
                return True
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿА-Яа-яЁё]{2,}", text)]
    words = [w for w in words if w not in CAT_SOUND_WORDS]
    if len(words) >= 6:
        from collections import Counter
        w, n = Counter(words).most_common(1)[0]
        # n >= 3: a name said twice in a short mixed-script reply ("HGAI ... HGAIM ... HGAI Meow")
        # is not a loop.
        if n >= 3 and n / len(words) > 0.3 and w not in _STOPWORDS:
            return True
    return False


_CJK_FUNCTION = set("のはがをにでとてもしたするいうな的了是在有和这那我你他也不就都은는이가을를에다고서도의")

_STOPWORDS = {"the", "a", "is", "of", "and", "to", "de", "la", "el", "que", "y", "e", "o", "do", "da", "в", "и", "не",
              "на", "meow", "miau", "мяу"}


_HANGUL = re.compile(r"[\uac00-\ud7a3]")
_CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_CJK_CLAUSE = re.compile(r"[，,、。；;！!？?：:\n]|所以|然后|而且|但是|でも|ので|から|けど")


def clause_repetition(text: str) -> bool:
    """ja / zh: the same clause said again in other words ("我可以说得出的，所以我会说得出，
    所以我可以说出，我会说了"). The word-based checks do not see this: CJK text has no
    spaces. Two or more clauses that share at least half their characters with an
    earlier clause. Code blocks are ignored."""
    text = re.sub(r"```.*?(?:```|$)", " ", text, flags=re.S)
    if len(_CJK_CHAR.findall(text)) < 8:
        return False
    clauses = [set(re.sub(r"[\s\W_]", "", c)) for c in _CJK_CLAUSE.split(text)]
    clauses = [c for c in clauses if len(c) >= 3 and sum(bool(_CJK_CHAR.match(x)) for x in c) >= 2]
    seen, dup = [], 0
    for c in clauses:
        if any(len(c & p) / len(c | p) >= 0.5 for p in seen):
            dup += 1
        seen.append(c)
    return dup >= 2


_PROJECT_NAME = re.compile(r"(HGAIM|HGAI|HGSoft|HG|DoubDu|Doubleduo)(?![A-Za-z])")


def _two_names(a: str, b: str) -> bool:
    """Two different project names side by side, with or without a particle ("HGAIM이야. HGAI Meow를")."""
    x, y = _PROJECT_NAME.match(a), _PROJECT_NAME.match(b)
    return bool(x and y and x.group(1) != y.group(1))


_CODE_BLOCK = re.compile(r"```.*?(?:```|$)", re.S)


def _prose(text: str) -> str:
    """The text without code blocks (code repeats names and keywords by nature)."""
    return _CODE_BLOCK.sub(" ", text or "")


# Common Latin-script prefixes: two different words often start with them ("conviene confirmar").
_LATIN_PREFIXES = frozenset("con com col cor pre pro des dis res rep ret rec int ent tra per sub sup exp ext inf ins par man mar com "
                            "imp inc ind est esp mon sen ser par".split())


def repetition_reasons(text: str) -> list[str]:
    out = []
    for block in _CODE_BLOCK.findall(text or ""):
        lines = [ln.strip() for ln in block.splitlines()[1:] if len(ln.strip()) >= 6 and ln.strip() != "```"]
        if lines and max(lines.count(x) for x in lines) >= 4:
            out.append("repeated_code")   # the same line four times: a loop in the generation
            break
    text = _prose(text)
    if _dominant_unit(text):
        out.append("repeated_word")
    sents = [_norm(s) for s in _SENT_SPLIT.split(text) if len(_norm(s)) >= 4]
    if len(sents) != len(set(sents)):
        out.append("repeated_sentence")
    words = re.findall(r"[가-힣A-Za-z0-9]+", text)
    grams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    # Two-word phrases repeat too ("무리하지 말고, 내일은 무리하지 말고") when they are long enough to matter.
    pairs = [(a, b) for a, b in zip(words, words[1:]) if len(a) >= 2 and len(b) >= 2 and len(a) + len(b) >= 6]
    if len(grams) != len(set(grams)) or len(pairs) != len(set(pairs)):
        out.append("repeated_phrase")
    if re.search(r"(.{3,20}?)\1\1", text):
        out.append("repeated_chars")
    if clause_repetition(text):
        out.append("repeated_clause")
    # "Gunsaw는 Gunsaw를", "나비는 나비야": the same word restarted right away.
    for a, b in zip(words, words[1:]):
        if a.lower() in CAT_SOUND_WORDS or _aliases(a, b) or _two_names(a, b):
            # "miau miau"; "DoubDu, Doubleduo"; "сервис ИИ HGAI, я HGAIM": two names, not one restarted
            continue
        if a == b and len(a) >= 2 and not a.isdigit():  # "산책하거나 산책하거나"
            out.append("stutter")
            break
        # One stem said twice with a different ending ("산책하거나 산책하지", "symbolic symploy").
        # Outside Korean a shared three-letter prefix is often two ordinary words ("o que quer",
        # "lo que quiere") or a year range ("1965 1967"), so there the pair must be two content
        # words of four letters or more.
        if (len(a) >= 3 and len(b) >= 2 and a != b and (a[:-1] == b[:-1] or (a[:3] == b[:3] and (_HANGUL.search(a) or a[:3].lower() not in _LATIN_PREFIXES)))
                and (_HANGUL.search(a) or _HANGUL.search(b)
                     or (min(len(a), len(b)) >= 4 and not (a.isdigit() and b.isdigit())
                         and a.lower() not in _STOPWORDS and b.lower() not in _STOPWORDS))):
            out.append("stutter")
            break
    return out


def abnormal_reasons(text: str, q: str) -> list[str]:
    out = []
    if "\ufffd" in text:
        out.append("replacement_char")  # undecodable bytes (U+FFFD)
    if _PARTICLE_STACK.search(text):
        out.append("broken_particles")
    if _JAMO.search(text):
        out.append("stray_jamo")
    for m in re.finditer(r"\b([A-Za-z]+)n't\b", text):
        if m.group(1).lower() not in _EN_NT_OK:
            out.append("malformed_english")
            break
    if re.search(r"[가-힣]냥[가-힣]{2,}", text) and not re.search(r"고양|냥이|냥냥|냥펀치", text):
        out.append("misplaced_nyang")
    if text.count("냥") > max(4, len(text) // 12):
        out.append("too_much_nyang")
    if re.search(r"\.{5,}|[!?]{4,}|(?:[.!?…]\s+){4,}", text):
        out.append("punctuation_run")
    return out


def relevance_reasons(q: str, text: str, cards: list[str], history_text: str, kind: str) -> list[str]:
    out = []
    qi, ai = intents(q), intents(text)
    hist_i = intents(history_text) if history_text else set()
    info = is_info_question(q)
    sentences = [x for x in _SENT_SPLIT.split(text) if _norm(x)]
    only_abstain = bool(sentences) and all(ABSTAIN.search(x) or re.search(r"공식|출처|확인|자료|official|source", x, re.I)
                                           for x in sentences)
    if info and kind == "free" and not only_abstain and "```" not in text:
        out.append("ungrounded_info")  # needs a reference card; v10 handles it
    ctx_i = qi | hist_i
    if "sad" in ai and not ({"sad", "sleep"} & ctx_i):
        out.append("unrelated_comfort")
    # A reply to something the user shares ("다이어리를 잃어버렸어") may bring in a related topic of its
    # own; only an information question must get an answer about what it asked.
    computed = _computed(q, text)
    if (ai & STRONG) - ctx_i - {"sad"} and not (ai & ctx_i):
        out.append("unrelated_topic")
    if qi and not (qi & ai):
        extra = ai - qi - {"greet", "thanks", "identity"} - ({"happy"} if "thanks" in qi else set())
        if extra:
            out.append("intent_mismatch")
    if q.rstrip().endswith("?") and len(_norm(text)) <= 4 and not (qi & ai):
        out.append("non_answer")
    # Content overlap with the question (or the recent conversation).
    if not ABSTAIN.search(text):
        q_ko, a_ko = ko_stems(q), ko_stems(text)
        q_en, a_en = en_words(q), en_words(text)
        ctx_ko = ko_stems(" ".join(cards) + " " + history_text)
        content = (q_ko | q_en)
        hangul = "".join(re.findall(r"[가-힣]+", text))
        shared = {st for st in q_ko if st in hangul} | (q_en & a_en) | (a_ko & ctx_ko & q_ko)
        if info and not computed and len(content) >= 2 and not shared and not (qi & ai) and len(_norm(text)) > 6:
            out.append("off_topic")
        # Echo: the reply only repeats the user's words ("고양이이다냥 오늘은 고양이다냥").
        if not computed and a_ko and a_ko <= q_ko | {"오늘"} and not (ai - {"greet"}) and len(_norm(text)) > 3 \
                and not re.search(r"좋다|좋아|그렇|맞아|알겠|축하|고마", text):
            out.append("echo")
    return out


_LATIN_SENT_START = re.compile(r"(?:^|[.!?¡¿…:;*~\n)\]»”\"^=<>]\s*|[-–—]\s+)$")


def _names_in(text: str, casual_numbers: bool) -> set[str]:
    """salient() for a reply. In text written in a Latin-script language every word is Latin, so
    there only a name-shaped token counts: capitalised inside a sentence, an acronym, or a word
    with digits; plus numbers. Code blocks and cat sounds are not claims."""
    prose = _prose(text)
    letters = re.findall(r"[^\W\d_]", prose)
    latin = sum(c.isascii() or c in "áéíóúâêôãõçñüàèìòùÁÉÍÓÚÑÇ" for c in letters)
    if not letters or latin / len(letters) < 0.6:
        return salient(prose, casual_numbers)
    out = set()
    for m in _SALIENT.finditer(EMOTICON.sub(" ", prose)):
        tok = m.group(0).strip(".:!-'")
        low = tok.lower()
        from .langs import CODE_WORDS
        if not tok or low in ALLOWED_NAMES or low in CAT_SOUND_WORDS or low in CODE_WORDS or low in ("discord", "fizzbuzz") or re.fullmatch(r"(?i)(?:m+r+[rp]*|p+r+r*|n+y+a+|h+i+s+s*)", tok):
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            if casual_numbers and float(tok) < 100 and not re.match(r"\s*(?:%|km|kg|years?|años|anos|лет|dollars?|euros?)", prose[m.end():]):
                continue
            out.add(low)
            continue
        start = _LATIN_SENT_START.search(prose[:m.start()]) is not None
        if re.search(r"\d", tok) or (len(tok) >= 2 and tok.isupper()) or (tok[0].isupper() and not start) or re.search(r"[a-z][A-Z]", tok):
            out.add(low)
    return out - {""}


def claim_reasons(text: str, q: str, cards: list[str], history_text: str) -> list[str]:
    """Names and numbers must come from the question, the cards or the conversation. A number the
    user asked to compute ("5 times 6" -> 30) is the answer, not a claim."""
    card_text = " ".join(cards)
    invented = _names_in(text, casual_numbers=not cards) - salient(card_text) - salient(q) - salient(history_text)
    if _ARITH_ASK.search(q):
        invented = {t for t in invented if not re.fullmatch(r"-?\d+(?:\.\d+)?", t)}
    return ["invented_names_or_numbers"] if invented else []


def card_coverage_reasons(text: str, cards: list[str], q: str, min_ko_overlap: float) -> list[str]:
    if not cards:
        return []
    card_text = " ".join(cards)
    out = []
    need_ko = ko_stems(card_text) - ko_stems(q)
    if len(need_ko) >= 3 and len(need_ko & ko_stems(text)) < min_ko_overlap * len(need_ko):
        out.append("drops_card_content")
    need = salient(card_text) - salient(q)
    if need and len(need & salient(text)) < max(1, len(need) // 2):
        out.append("drops_card_names")
    return out


_SCRIPTS = {"hangul": r"[\uac00-\ud7a3\u3131-\u318e]", "kana": r"[\u3040-\u30ff]", "han": r"[\u3400-\u9fff]",
            "cyrillic": r"[\u0400-\u04ff]"}
_ALLOWED = {"ko": {"hangul"}, "ja": {"kana", "han"}, "zh-Hans": {"han"}, "zh-Hant": {"han"}, "ru": {"cyrillic"}, "es": set(), "pt": set()}
_NAMES_OK = ("덥듀",)
# a question about another language or script may get an answer that quotes it
_NAMES_A_LANGUAGE = re.compile(r"일본어|일어|중국어|한자|한문|러시아어|가타카나|히라가나|번역|뭐라고|어떻게 (?:써|읽|말)", re.I)  # the developer's Korean name may appear in any language


def _foreign_script(text: str, q: str, lang: str) -> bool:
    """A word in a script the answer language does not use, and the question did not
    either: Korean inside Japanese ("日本の라方"), Japanese kana inside Chinese, Cyrillic
    inside Spanish, and so on."""
    allowed = _ALLOWED.get(lang)
    if allowed is None:
        return False
    t = text
    for n in _NAMES_OK:
        t = t.replace(n, "")
    for name, pat in _SCRIPTS.items():
        if name in allowed:
            continue
        if re.search(pat, t) and not re.search(pat, q):
            return True
    return False


def language_reasons(text: str, q: str, lang: str | None = None) -> list[str]:
    """The reply must be in the answer language: `lang` when the caller decided it
    (engine: query_lang with the previous turn, or the language the user asked for), else the
    language of `q`. Code blocks are not prose: only the words around them are checked."""
    if "```" in (text or ""):
        prose = _prose(text).strip()
        if len(re.findall(r"[^\W\d_]", prose)) < 2:
            return [] if text.strip() else ["bad_length"]
        text = prose
    from .langs import is_translation_request, route_lang, detect_lang
    from .requests import language_request
    switched = lang is not None and language_request(q) == lang
    if lang is not None and is_translation_request(q) and not switched:
        return ["bad_length"] if not text or len(text) < 1 or len(text) > 700 else []
    ml = route_lang(q) if lang is None else (None if lang in ("ko", "en") else lang)
    if ml is not None:  # ja / zh / ru / es / pt: the reply must be in the same language
        from .dataprep import language_reasons as lang_check
        if not text or len(text) < 2 or len(text) > 700:
            return ["bad_length"]
        from .langs import detect_lang
        from .requests import known_names
        # Latin project and company names ("HGSoft的项目有HigraOS、CUNeural…") are not another language.
        names = [n for n in known_names() if len(n) >= 4]
        bare = re.sub(r"(?i)(?<![A-Za-z])(?:" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")(?![A-Za-z])", " ", text) \
            if names else text
        if len(re.findall(r"[^\W\d_]", bare)) >= 2:
            text_l = bare
        else:
            text_l = text
        d = detect_lang(text_l)
        if d is None or lang_check(text_l, ml, min_share=0.5) or (d != ml and not (d.startswith("zh") and ml.startswith("zh"))):
            return ["language_mismatch"]
        # Scripts of the question are allowed in the reply only when the reply is in the question's language.
        qd = detect_lang(q) or ml
        if _foreign_script(text, q if qd[:2] == ml[:2] else "", ml):
            return ["mixed_script"]
        return []
    english_q = (lang == "en") if lang is not None else (bool(re.search(r"[A-Za-z]", q)) and not re.search(r"[가-힣]", q))
    if not text or len(text) < 2 or len(text) > 700:
        return ["bad_length"]
    # The developer's Korean name next to the English one ("DoubDu (덥듀)") is not Korean text.
    if english_q and re.search(r"[가-힣]", re.sub(r"\(?덥듀\)?", "", text)):
        return ["language_mismatch"]
    if not english_q and not re.search(r"[가-힣]", text):
        return ["language_mismatch"]
    # Chinese, kana or Cyrillic inside a Korean reply ("HGAIM是…에서 만든") when the question had none
    qd = detect_lang(q) if q else None
    if not english_q and _foreign_script(text, q if qd in (None, "ko") else "", "ko") and not (_NAMES_A_LANGUAGE.search(q) and not switched):
        return ["mixed_script"]
    return []


# Words of politics and history. The 2026 web tests got Korean political/historical
# word salad for foreign-language questions; none of HGAIM's topics need these
# words unless the user brought the subject up.
_DRIFT_TERMS = [
    "대통령", "정부", "국회", "정당", "선거", "국회의원", "총리", "독립운동", "일제", "왕조", "전쟁", "혁명", "쿠데타",
    "민주화", "공산", "정권", "여당", "야당", "국왕", "황제", "식민", "임시정부", "조선총독",
    "大統領", "政府", "国会", "選挙", "首相", "戦争", "王朝", "帝国", "革命", "植民", "政権",
    "总统", "總統", "国会", "國會", "选举", "選舉", "战争", "戰爭", "帝國", "殖民", "共产", "共產", "政权", "政權", "皇帝",
]
_DRIFT_WORDS = re.compile(
    r"\b(?:president|government|parliament|election|minister|dynasty|empire|revolution|colonial|communis[tm]|regime|"
    r"senate|emperor|military coup|war|wars|президент\w*|правительств\w*|парламент\w*|выбор\w*|войн\w*|импери\w*|"
    r"революц\w*|династи\w*|министр\w*|царь|presidente|gobierno|elecci\w*|guerra|imperio|revoluci\w*|dinast\w*|"
    r"ministro|governo|elei[çc]\w*|imp[ée]rio|revolu[çc]\w*)\b", re.I)


def drift_reasons(q: str, text: str) -> list[str]:
    ql = q.lower()
    for t in _DRIFT_TERMS:
        if t in text and t not in q:
            return ["unrelated_politics_history"]
    for m in _DRIFT_WORDS.finditer(text):
        if m.group(0).lower() not in ql:
            return ["unrelated_politics_history"]
    return []


_CAT_WORDS = re.compile(r"にゃ|ニャ|喵|мяу|miau|meow|냥|다냥", re.I)


def fragment_reasons(q: str, text: str) -> list[str]:
    """A reply with almost nothing of its own ("HGSoft, meow.", "에.", "…にゃ")."""
    rest = _CAT_WORDS.sub(" ", text)
    for w in set(re.findall(r"[^\W\d_]+", q)):
        if len(w) >= 2:
            rest = rest.replace(w, " ")
    letters = re.findall(r"[^\W\d_]", rest)
    return ["fragment"] if len(letters) < 3 else []


_HAN_KATA = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u30a0-\u30ff]")
_ML_STOP = {"como", "para", "esto", "esta", "este", "isso", "essa", "esse", "voce", "você", "pode", "puede", "quiero",
            "quero", "sobre", "where", "что", "это", "как", "можно", "мне", "тебя", "меня", "очень"}
_ML_INFO = {
    "ja": r"何|誰|だれ|いつ|どこ|なぜ|どんな|どう|どうやって|どれ", "zh-Hans": r"什么|谁|哪|何时|为什么|是什么|怎么|怎样|如何",
    "zh-Hant": r"什麼|誰|哪|何時|為什麼|是什麼|怎麼|怎樣|如何",
    "ru": r"\b(?:что|кто|где|когда|почему|какой|какая|какие|как|зачем|сколько)\b", "es": r"qu[eé]|qui[eé]n|d[oó]nde|cu[aá]ndo|por qu[eé]|cu[aá]l|c[oó]mo",
    "pt": r"o que|quem|onde|quando|por que|qual|como",
}


def ml_units(text: str, lang: str) -> set[str]:
    """Content units for ja / zh / ru / es / pt: CJK bigrams that contain a Han or
    katakana character (particles alone do not count), else 5-letter word stems."""
    if lang in ("ja", "zh-Hans", "zh-Hant"):
        chars = re.sub(r"[\s\W\d_A-Za-z]", "", text)
        return {chars[i:i + 2] for i in range(len(chars) - 1) if _HAN_KATA.search(chars[i:i + 2])}
    return {w[:5] for w in re.findall(r"[^\W\d_]{4,}", text.lower()) if w not in _ML_STOP}


def ml_relevance_reasons(q: str, text: str, lang: str, kind: str, history_text: str = "") -> list[str]:
    """ja / zh / ru / es / pt: the Korean/English overlap checks do not see these
    scripts. A reply must share content with the question (or the conversation),
    and a factual question about a named thing needs a reference card."""
    from .fastpath import greeting
    from .langs import intent_of
    if intent_of(q, lang) or greeting(q, lang):
        return []
    out = []
    names = {w for w in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", q) if w.lower() not in ALLOWED_NAMES}
    info = re.search(_ML_INFO.get(lang, r"$^"), q, re.I)
    if info and kind == "free" and (names or re.search(r"\d", q)) and not ABSTAIN.search(text) and "```" not in text \
            and not (_ARITH_ASK.search(q) and re.search(r"\d", text)):
        out.append("ungrounded_info")
    qu = ml_units(q, lang)
    au = ml_units(text, lang) | ml_units(history_text, lang)
    asks = bool(info)
    computed = _computed(q, text)
    from .requests import known_names
    known = any(n in text.lower() for n in known_names() if len(n) >= 4)
    if asks and not computed and not (kind == "knowledge" and known) and len(qu) >= 2 and not (qu & au) \
            and not (names and any(n.lower() in text.lower() for n in names)):
        out.append("off_topic")
    return out


_EQUATION = re.compile(r"\d\s*[+\-*/×÷xX]\s*\d+\s*=")
_ARITH_ASK = re.compile(r"\d|더하기|빼기|곱하기|나누기|계산|plus|minus|times|divided|calculat|sum|足す|引く|加|减|乘|除"
                        r"|плюс|минус|умнож|раздел|más|menos|mais|vezes|dividid", re.I)
_SENT_END = re.compile(r"[.!?。！？…~)\]」』:3>]\s*$|[다요냥죠까네]\s*$")


def _computed(q: str, text: str) -> bool:
    """The question asks for a calculation with two or more numbers and the reply gives a number."""
    return bool(_ARITH_ASK.search(q)) and len(re.findall(r"\d+", q)) >= 2 and bool(re.search(r"\d", text))


def irrelevant_arithmetic_reasons(q: str, text: str, history_text: str = "") -> list[str]:
    """An equation in a reply to a question that asked nothing numeric ("안녕" -> "3+4=7")."""
    if _EQUATION.search(text) and not _ARITH_ASK.search(q) and not _EQUATION.search(history_text or ""):
        return ["irrelevant_arithmetic"]
    return []


def prompt_copy_reasons(q: str, text: str) -> list[str]:
    """The reply repeats the question instead of answering it."""
    nq, nt = _norm(q), _norm(text)
    if len(nq) >= 6 and nt and (nt == nq or (nq in nt and len(nq) >= 0.7 * len(nt))):
        return ["prompt_copy"]
    return []


def incomplete_reasons(text: str, finish_reason: str | None) -> list[str]:
    """A reply cut by the token limit or deadline in the middle of a sentence."""
    if finish_reason in ("length", "deadline", "context_full", "cancelled") and text and not _SENT_END.search(text):
        return ["incomplete_sentence"]
    return []


def last_sentence_end(text: str) -> int:
    """Index just past the last sentence end in text, 0 if none."""
    best = 0
    for m in re.finditer(r"[.!?。！？…]+[)\]」』\"']*(?=\s|$)|[。！？]", text):
        best = m.end()
    return best


# Defects of form: the reply is empty, cut off, repeated, copied, in the wrong language or
# script, or does arithmetic nobody asked for. These never depend on what the answer says.
FORM_DEFECTS = frozenset({"empty", "echo", "repeated_code", "prompt_copy", "language_mismatch", "mixed_script", "repeated_chars",
                          "repeated_phrase", "repeated_sentence", "repeated_word", "repeated_clause", "stutter",
                          "incomplete_sentence", "irrelevant_arithmetic", "wrong_arithmetic", "stray_jamo", "broken_particles",
                          "punctuation_run", "malformed_english", "replacement_char", "deadline", "cancelled", "context_full", "length"})
# Guarded Neural rejects a reply with a form defect or one that does not answer the
# question (off topic, a definition invented for a fragment, low confidence). The
# grounding heuristics (ungrounded_info, invented_names_or_numbers, card coverage) are
# reported but not enforced: with no knowledge cards they also flag correct answers.
def _norm_reply(t: str) -> str:
    return re.sub(r"[\W_]+", "", t or "").lower()


_SELF = {"i", "i'm", "im", "hgaim", "hgai", "it", "this", "that", "he", "she", "they", "doubdu", "덥듀", "나", "저", "나는", "저는"}
_AI_CLAIM_LAT = re.compile(r"(?:^|[.!?]\s+|\n)([A-Za-z][\w-]{1,30})\s+(?:is|was)\s+an?\s+(?:[\w-]+\s+){0,3}AI\b", re.I)
_AI_CLAIM_KO = re.compile(r"(?:^|[.!?]\s+)([가-힣A-Za-z0-9]{2,20}?)(?:은|는|이|가)\s+[^.!?\n]{0,25}(?:(?<![A-Za-z])AI(?![A-Za-z])|인공지능)")


def _grams(text: str, n: int = 3) -> set:
    """Word n-grams (character n-grams for text without spaces: ja / zh)."""
    w = re.findall(r"\w+", (text or "").lower())
    if len(w) < n + 1 and len(text or "") > 12:
        c = re.sub(r"\W+", "", text.lower())
        return {c[i:i + 4] for i in range(len(c) - 3)}
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def context_reasons(q: str, text: str, history: list, saw_history: bool = True) -> list[str]:
    """Conversation-state defects of a reply, given the earlier (user, assistant) turns.

    copied_history: the reply repeats an earlier assistant reply, or a third of its word
        3-grams (at least two) come from one, although this question differs from the one that reply
        answered (a repeated question may get a repeated answer: that is not flagged).
        Not checked for a reply generated without the earlier turns (saw_history=False);
    stale_subject: the reply is about a word the user typed alone in an EARLIER turn
        ("Afgwv"), which this question does not mention;
    identity_misattribution: the reply calls something other than HGAIM an AI made by
        DoubDu / HGSoft ("Afgwv is a AI made by DoubDu")."""
    out = []
    t = _norm_reply(text)
    nq = _norm_reply(q)
    mine = _grams(text)
    if len(t) >= 3 and saw_history:
        for u, a in history:
            na = _norm_reply(a)
            if not na or _norm_reply(u) == nq:
                continue
            theirs = _grams(a)
            # an identical short reply ("써서 [1:-1]" to 응, 왜?, ㅋㅋ) is a copy too
            if t == na or (len(t) >= 6 and ((min(len(t), len(na)) >= 8 and (t in na or na in t)) or
                           (len(mine) >= 3 and len(mine & theirs) >= 2 and len(mine & theirs) / len(mine) >= 0.34))):
                out.append("copied_history")
                break
    ql = q.lower()
    for u, _ in history:
        words = u.split()
        if not (1 <= len(words) <= 2):
            continue
        for w in words:
            w = w.strip("?!.,~").lower()
            if len(w) >= 4 and w not in ql and w in text.lower() and w not in _SELF:
                out.append("stale_subject")
                break
        if "stale_subject" in out:
            break
    if re.search(r"DoubDu|덥듀|Doubleduo|HGSoft|HG Company", text):
        subjects = [m.group(1) for m in _AI_CLAIM_LAT.finditer(text)] + [m.group(1) for m in _AI_CLAIM_KO.finditer(text)]
        if any(s.lower() not in _SELF and not s.lower().startswith(("hgaim", "hgai", "나는", "저는")) for s in subjects):
            out.append("identity_misattribution")
    # a misspelled developer or model name ("DoubDi", "DoubDb", "HGAIN") is a wrong fact
    typo = (any(n.lower() not in ("doubdu", "doubleduo") for n in re.findall(r"(?<![A-Za-z])Doub[A-Za-z]+", text))
            or re.search(r"(?<![A-Za-z])HGAI[A-LN-Z]", text))
    if typo and "identity_misattribution" not in out:
        out.append("identity_misattribution")
    return out


_SELF_ID = re.compile(r"HGSoft|덥듀|DoubDu|Doubleduo|HGAIM", re.I)
_ID_TOPIC = re.compile(r"HGSoft|HGAI|덥듀|DoubDu|Doubleduo|UniBlocks|ArenaSaw|이름|\bname\b", re.I)


def unprompted_identity_reasons(q: str, text: str) -> list[str]:
    """The reply introduces HGAIM / HGSoft / DoubDu although the question is not about
    identity, the developer or one of HGSoft's projects ("고마워" -> "나는 HGAIM이야...")."""
    if _SELF_ID.search(text) and "identity" not in intents(q) and not _ID_TOPIC.search(q) and not asks_about_self(q):
        return ["unprompted_identity"]
    return []


def asks_about_self(q: str) -> bool:
    """An identity question in any of the eight languages ("너는 어떤 AI야?", "是誰創造了你？",
    "あなたを作ったのは誰？"): introducing HGAIM is then the answer, not an unprompted intro."""
    from .identity import PATTERNS, intent
    langs = {lg for by_lang in PATTERNS.values() for lg in by_lang}
    return any((intent(q, lg) or "").startswith("who_") for lg in langs)


CONTEXT_DEFECTS = frozenset({"copied_history", "stale_subject", "identity_misattribution", "unprompted_identity"})


GUARD_REJECT = FORM_DEFECTS | CONTEXT_DEFECTS | {"identity_contradiction", "unconfirmed_claim", "tone_mismatch", "off_topic", "unrelated_topic", "unrelated_politics_history", "unrelated_comfort",
                               "intent_mismatch", "non_answer", "fragment", "low_confidence", "bad_length"}


def check_reply(q: str, text: str, *, cards=(), history_text: str = "", kind: str = "free",
                logprob: float | None = None, min_logprob: float = -2.2, min_ko_overlap: float = 0.4,
                lang: str | None = None, finish_reason: str | None = None) -> CheckResult:
    """kind "creative": a story, poem or role-play (requests.creative_request). It invents on purpose:
    topic overlap, invented names, grounding and self-introduction are not checked; form, language,
    repetition, word salad, drift and arithmetic still are. A question about a project, the game,
    the company or the developer may use what identity.json confirms (it counts as context), and
    a reply that calls one of them an AI is rejected (identity_contradiction)."""
    from .requests import about_identity_facts, fact_text, identity_contradiction
    cards = list(cards)
    reasons = []
    creative = kind in ("creative", "lang_switch", "tone_switch", "ability")   # the topic is the request itself
    facts = about_identity_facts(q)
    # The user asked for answers in another language: the reply cannot share words with the
    # question, so topic overlap and "invented" Latin words are not measured; everything else is.
    from .langs import detect_lang
    qd = detect_lang(q) if lang is not None else None
    cross = bool(qd and lang and qd[:2] != lang[:2])
    if facts:
        history_text = (history_text + " " + fact_text()).strip()
    if not text.strip():
        reasons.append("empty")
    reasons += irrelevant_arithmetic_reasons(q, text, history_text)
    reasons += prompt_copy_reasons(q, text)
    reasons += incomplete_reasons(text, finish_reason)
    if logprob is not None and logprob < min_logprob:
        reasons.append("low_confidence")
    reasons += language_reasons(text, q, lang)
    reasons += repetition_reasons(text)
    reasons += abnormal_reasons(text, q)
    if not creative and not cross:
        rel = relevance_reasons(q, text, cards, history_text, "knowledge" if facts and kind == "free" else kind)
        reasons += rel
        if lang not in (None, "ko", "en"):
            reasons += ml_relevance_reasons(q, text, lang, "knowledge" if facts and kind == "free" else kind, history_text)
    reasons += drift_reasons(q, text)
    if not creative and not facts:
        reasons += unprompted_identity_reasons(q, text)
    reasons += fragment_reasons(q, text)
    if not creative and not cross:
        reasons += claim_reasons(text, q, cards, history_text)
    if facts and "off_topic" in reasons:
        from .requests import known_names
        if any(n in text.lower() for n in known_names() if len(n) >= 4):
            reasons.remove("off_topic")   # the answer is about a confirmed project or the developer
    if identity_contradiction(q, text):
        reasons.append("identity_contradiction")
    from .requests import unconfirmed_project_claim
    if not creative and unconfirmed_project_claim(q, text):
        reasons.append("unconfirmed_claim")
    from .arith import arithmetic_reasons
    reasons += arithmetic_reasons(text)
    reasons += card_coverage_reasons(text, cards, q, min_ko_overlap)
    reasons = list(dict.fromkeys(reasons))
    return CheckResult(not reasons, reasons)

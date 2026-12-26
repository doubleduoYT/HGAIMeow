"""Korean 냥체 for training replies: every ordinary reply speaks it at least once.

`common.ko_cat` only touches the very end of a reply and gives up on questions and polite
endings, so many Korean replies stayed plain. `ko_nyang` picks a sentence that can carry the
ending and conjugates it the way the project's own dialogues do:

    서울이야.  -> 서울이다냥.        처음 들어 봐.   -> 처음 들어 봐냥.
    모르겠어.  -> 모르겠다냥.        오늘 뭐 했어?   -> 오늘 뭐 했어냥?
    쉬세요.    -> 쉬면 좋겠다냥.     태평양이에요. -> 태평양이다냥.   (never "~요냥")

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
                   r"올해|새해|이해|오해|(?:^|\s)(?:분야|시야|중요|필요|수요|개요|주요|강요|동요|소요)|들판)$")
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
# code, lists, and "key: value" lines ("미국: 포드, 테슬라")
_BLOCK = re.compile(r"```|`|^\s*(?:[-*•]|\d+[.)])\s|^[^:\n]{1,30}:\s[^\n]*\n+[^:\n]{1,30}:\s", re.M)


# --- 요 endings. "~요냥" is not this character's voice: a polite sentence that takes 냥 is
# conjugated to 다냥, and the other 요 sentences of the reply follow it to plain speech.
_FIXED = {  # sentence tail -> (with 냥, plain)
    "안녕하세요": ("안녕이다냥", "안녕"), "어서 오세요": ("잘 왔다냥", "어서 와"),
    "축하드려요": ("축하한다냥", "축하해"), "감사해요": ("고맙다냥", "고마워"),
    "애쓰셨어요": ("애썼다냥", "애썼어"), "많으셨어요": ("많았다냥", "많았어"), "힘드셨어요": ("힘들었다냥", "힘들었어"),
    "힘드셨겠어요": ("힘들었겠다냥", "힘들었겠어"), "되었다니 다행이에요": ("됐다니 다행이다냥", "됐다니 다행이야"),
    "물어봐요": ("물어보면 된다냥", "물어봐"), "나눠요": ("나누면 좋겠다냥", "나누자"),
    "드세요": ("먹으면 좋겠다냥", "먹어 봐"), "저도 즐거웠어요": ("나도 즐거웠다냥", "나도 즐거웠어"),
    "만드세요": ("만들면 좋겠다냥", "만들어 봐"), "달라요": ("다르다냥", "달라"), "몰라요": ("모른다냥", "몰라"),
    "배워요": ("배운다냥", "배워"), "도와요": ("돕는다냥", "도와"), "불러요": ("부른다냥", "불러"),
    "반가워요": ("반갑다냥", "반가워"), "흘러요": ("흐른다냥", "흘러"),
    "바빠요": ("바쁘다냥", "바빠"), "예뻐요": ("예쁘다냥", "예뻐"), "아파요": ("아프다냥", "아파"),
    "기뻐요": ("기쁘다냥", "기뻐"), "슬퍼요": ("슬프다냥", "슬퍼"), "나빠요": ("나쁘다냥", "나빠"), "커요": ("크다냥", "커"),
    "주셔도 괜찮아요": ("줘도 괜찮다냥", "줘도 괜찮아"),
    "그래요": ("그렇다냥", "그래"), "아니요": ("아니다냥", "아니")}
_HA_ADJ = ("필요|중요|가능|불가능|행복|유명|다양|비슷|편안|안전|건강|간단|충분|적당|편리|복잡|특별|소중|따뜻|훌륭|완벽|"
           "정확|확실|궁금|피곤|심심|조용|깨끗|신선|부드러워|독특|유용|위험|똑똑|귀여워|시원|친절|단순|강력|풍부|뚜렷")
_C_ADJ = "많적높낮같싶좋넓좁깊얕짧작맑밝괜찮굵얇옳낫"      # adjective stems ending in a consonant


_ASK = {"하": "해", "가": "가", "주": "줘", "보내": "보내", "쉬": "쉬어", "오": "와", "보": "봐", "읽으": "읽어", "있으": "있어"}


def _jong(ch: str) -> int:
    return (ord(ch) - 0xAC00) % 28 if "가" <= ch <= "힣" else -1


def _with(ch: str, jong: int) -> str:
    return chr(ord(ch) - _jong(ch) + jong)


_HA_ADJ2 = ("적합|불편|가득|저렴|튼튼|심각|순수|위대|거대|동일|용이|양호|불가피|원활|활발|유리|불리|부족|익숙|유사|밀접|신비|일정|당연|"
            "타당|적절|부적절|상이|무관|고유|엄격|평범|선명|화려|단단|부유|가난|건조|습|온화|쾌적|강인|날씬|느긋|솔직|성실|"
            "신중|우수|탁월|저명|희귀|드문|미묘|모호|명확|분명|불분명|정당|부당|긴급|시급|절실|막대|방대|무한|유일|영원|불안정|"
            "불안|초조|답답|억울|서운|섭섭|허전|창피|민망|죄송|미안|선선|편편")
_HA_ADJ1 = "못|착|강|약|급|흔|편|선|심|진|험|순|후|귀|천|독"    # only as a whole word: 급하다, but 공급한다
_V_ADJ = re.compile(r"(?:^|[^가-힣]|[가-힣])(?:크|다르|빠르|나쁘|바쁘|예쁘|아프|기쁘|슬프|고프|비싸|느리|흐리|아니|뛰어나|게으르|서투르|"
                    r"푸르|누르|이르|쓰리|시리|어리|여리|질기|차갑|짜|희|둥그)$")
_NIDA = re.compile(r"니다$")
_NIDA_IN = re.compile(r"([^.!?~…\n]*니다)(?![가-힣'\"’”」』])")


def _ha_adj(stem: str) -> bool:
    """중요하-, 급하-: a 하다 adjective (plain form ~하다), not a verb (~한다)."""
    return bool(re.search(rf"(?:{_HA_ADJ}|{_HA_ADJ2})하$|(?:^|[^가-힣])(?:{_HA_ADJ1})하$", stem))


def _nida(body: str) -> str | None:
    """합니다 -> 한다, 파리입니다 -> 파리다, 많습니다 -> 많다: the plain form of a formal statement."""
    if not _NIDA.search(body) or len(body) < 3:
        return None
    for a, b in (("축하드립니다", "축하한다"), ("감사드립니다", "고맙다"), ("감사합니다", "고맙다"), ("죄송합니다", "미안하다"),
                 ("깁니다", "길다"), ("멉니다", "멀다"), ("힘듭니다", "힘들다")):
        if re.search(rf"(?:^|[^가-힣]){a}$", body):
            return body[:-len(a)] + b
    b = re.sub(r"드리(?=겠습니다$)", "주", re.sub(r"드립(?=니다$)", "줍", body))[:-2]     # without 니다
    if b.endswith("습"):
        stem = b[:-1]
        j = _jong(stem[-1:] or "a")
        if stem.endswith("않"):
            before = re.sub(r"\s*지\s*않$", "", stem)
            adj = _ha_adj(before) or re.search(rf"(?:[{_C_ADJ}쉽렵깝겁답럽맵춥덥])$", before) or _V_ADJ.search(before)
            return stem + ("다" if adj else "는다")
        if j in (18, 20) or stem[-1:] in _C_ADJ or (j == 17 and not re.search(r"(?:입|잡|씹|뽑|돕|굽|줍|눕|접|집|꼽|업|뵙)$", stem)):
            return stem + "다"
        return stem + "는다"
    if _jong(b[-1]) != 17:
        return None
    if b.endswith("입") and not b.endswith(("보입", "쓰입", "먹입", "붙입", "줄입", "높입", "움직입", "모입", "섞입", "쌓입", "놓입", "속입", "들입", "기울입")):
        prev = b[:-1].rstrip()[-1:]
        return b[:-1].rstrip() + ("다" if _jong(prev) == 0 else "이다")                       # 태평양이다, 파리다
    stem = b[:-1] + _with(b[-1], 0)
    if _V_ADJ.search(stem) or _ha_adj(stem):
        return stem + "다"
    return b[:-1] + _with(b[-1], 4) + "다"


def _unyo(body: str, question: bool = False) -> tuple[str, str] | None:
    """(냥 form, plain form) of a sentence that ends in 요 or 니다; None when it does not."""
    if question and body.endswith("니까") and len(body) > 3:
        b = body[:-2]
        if b.endswith("습"):
            return b[:-1] + "냥", b[:-1] + "나"
        if _jong(b[-1]) == 17:
            stem = b[:-1] + _with(b[-1], 0)
            return stem + "냥", stem[:-1] + "인가" if b.endswith("입") else stem + "나"
    if not question and (plain := _nida(body)):
        return plain + "냥", plain
    body = re.sub(r"십시오$", "세요", body)
    if not question and re.search(r"[가-힣]시다$", body) and _jong(body[-3]) == 17 and not body.endswith("읍시다"):
        b = body[:-3] + _with(body[-3], 0) + "자"                    # 갑시다 -> 가자냥
        return b + "냥", b
    if not body.endswith("요") or len(body.split()[-1]) < 2 or re.search(r"(?:^|\s)(?:중|필|수|개|주|강|동|소)요$", body):
        return None
    if not question:
        for k in sorted(_FIXED, key=len, reverse=True):
            if body == k or body.endswith(k) and (" " in k or re.search(r"(?:^|\s)$", body[:-len(k)])):
                return body[:-len(k)] + _FIXED[k][0], body[:-len(k)] + _FIXED[k][1]
    b = body[:-1]                                                   # without 요
    if question:
        b = re.sub(r"도와드릴까$", "도와줄까", re.sub(r"해 드릴까$", "해 줄까", b))
        b = "안녕" if body == "안녕하세요" else re.sub(r"(?:으)?세$", "", b) if b.endswith("세") else b
        b = re.sub(r"(?:이에|이예)$", "이야", re.sub(r"(?<!이)예$", "야", b))
        return b + "냥", (b + "니" if body.endswith("세요") and body != "안녕하세요" else b)
    if re.search(r"(?:이에|이예|니에|니예)$", b):
        return b[:-1] + "다냥", b[:-1] + "야"                       # 태평양이에요, 아니에요
    if b.endswith("예"):
        return b[:-1] + "다냥", b[:-1] + "야"                       # 거예요, 나무예요
    if b.endswith("세"):                                            # requests: 쉬세요, 읽으세요
        stem = re.sub(r"말씀해 주$", "말해 주", b[:-1])
        if stem.endswith("지 마"):
            return stem[:-1] + "않으면 좋겠다냥", stem
        plain = next((stem[:-len(k)] + v for k, v in _ASK.items() if stem.endswith(k)), stem + "면 좋겠어")
        return stem + "면 좋겠다냥", plain
    if len(b) > 1 and b[-1] in "어네죠" and _jong(b[-2]) in (18, 20):   # 했어요, 있네요, 없죠
        return b[:-1] + "다냥", b[:-1] + "어"
    if b.endswith("게") and len(b) > 1 and _jong(b[-2]) == 8:       # 알려 드릴게요 -> 알려 주겠다냥
        head = re.sub(r"드릴$", "줄", b[:-1])
        stem = head[:-1] if head.endswith("을") else head if re.search(r"(?:만들|놀|살|팔|열)$", head) \
            else head[:-1] + _with(head[-1], 0)
        return stem + "겠다냥", head + "게"
    if b.endswith("해"):
        return b[:-1] + ("하다냥" if _ha_adj(b[:-1] + "하") else "한다냥"), b
    if b.endswith("돼"):
        return b[:-1] + "된다냥", b
    if len(b) > 1 and b[-1] in "아어" and b[-2] in _C_ADJ:
        return b[:-1] + "다냥", b                                   # 많아요, 괜찮아요
    if len(b) > 1 and b[-1] in "아어" and re.search(r"(?:살|만들|놀|알|열|팔|울)$", b[:-1]):
        return b[:-2] + _with(b[-2], 4) + "다냥", b                 # 살아요 -> 산다냥
    if re.search(r"(?:끓|먹|읽|입|찾|앉|씻|믿|웃|늙|녹|죽|잡|받|신|남|넘|뜯|닫)[아어]$", b):
        return b[:-1] + "는다냥", b                                 # 먹어요 -> 먹는다냥
    if re.search(r"(?:^|\s)(?:오|가|나오|나가|보내|지내|자라|변하|잘하)네$", b):
        return b[:-2] + _with(b[-2], 4) + "다냥", b                 # 오네요 -> 온다냥
    if len(b) > 1 and b[-1] == "네" and b[-2] in _C_ADJ:
        return b[:-1] + "다냥", b
    if re.search(r"(?:고마|쉬|어려|가까|무서|귀여|즐거|아름다|더|추|차가|뜨거|가벼|무거|새로|부드러|매|두꺼|아쉬|반가|그리|싱거|시끄러)워$", b):
        x = b[:-1]
        return x[:-1] + _with(x[-1], 17) + "다냥", b                # 쉬워요 -> 쉽다냥
    if b[-1] in "려여" and len(b) > 1:                              # 걸려요 -> 걸린다냥, 보여요 -> 보인다냥
        return b[:-1] + ("린" if b[-1] == "려" else "인") + "다냥", b
    if b[-1] in "줘와봐가나서":
        x = {"줘": "준", "와": "온", "봐": "본", "가": "간", "나": "난", "서": "선"}[b[-1]]
        if b[-1] in "줘와가나서" or b.endswith("해봐"):
            return (b + "냥" if b[-1] == "봐" else b[:-1] + x + "다냥"), b
    return b + "냥", b                                              # not derivable: at least never 요냥


# 요냥, or 냥 on a formal ending: 입니다냥, 합니다냥 (a ㅂ-final syllable before 니다; not 아니다냥)
_POLITE_NYANG = re.compile("(?:요|[" + "".join(chr(c) for c in range(0xAC00 + 17, 0xD7A4, 28)) + "]니다)냥")


def polite_nyang(text: str) -> bool:
    return bool(_POLITE_NYANG.search(text or ""))


def yo_to_da(text: str) -> str:
    """Rewrite every "~요냥" and "~니다냥" of a finished reply ("쉬세요냥." -> "쉬면 좋겠다냥.",
    "서울입니다냥." -> "서울이다냥.")."""
    def one(m):
        new = _unyo(m.group(1), "?" in m.group(2))
        return (new[0] if new else m.group(1) + "냥") + m.group(2)
    return re.sub(r"([^.!?~…\n]*(?:[가-힣]요|니다))냥([.!?~…]*)", one, text or "")


def _follow(text: str) -> str:
    """The remaining 요 and 니다 sentences of a reply that now speaks 다냥, in plain speech."""
    text = _NIDA_IN.sub(lambda m: _nida(m.group(1)) or m.group(1), text)

    def one(m):
        new = _unyo(m.group(1), "?" in m.group(2))
        return (new[1] if new else m.group(1)) + m.group(2)
    text = re.sub(r"(?<=[가-힣])죠(?=[.!?~…]|$)", "지", _SENT.sub(one, text))
    for a, b in (("저도", "나도"), ("저는", "나는"), ("제가", "내가"), ("네,", "응,")):
        text = re.sub(rf"(?<![가-힣]){a}(?=\s)", b, text)
    return text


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
    if "," in body and not body.endswith("요") and all(len(x.split()) <= 1 for x in body.split(",")):
        return None                                      # a list: "수박, 키위, 복숭아"
    if body.count("(") != body.count(")") or body.count('"') % 2 or body.count("'") % 2:
        return None                                      # inside a quotation or an action
    if any(last.strip("~!?.") .endswith(m) for m, k, _ in find_markers(last, "ko") if k != "emoticon"):
        return None                                      # "먀아", "골골송": already a cat sound
    if (yo := _unyo(body, "?" in punct)):
        return yo[0]
    if "?" in punct:
        return body + "냥" if _QUESTION.search(body) else None
    return _statement(body) if _STATEMENT.search(body) else None


def ko_nyang(text: str, second: bool = False) -> str:
    """`text` with 냥 on its last sentence that can carry it (a statement before a question);
    `second`: also on an earlier one when the reply has three sentences or more."""
    if text and _POLITE_NYANG.search(text) and not _BLOCK.search(text):
        return _follow(yo_to_da(text))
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
    if any(m.group(1).endswith(("요", "니다", "니까", "십시오")) for m, _ in chosen):
        out = _follow(out)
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

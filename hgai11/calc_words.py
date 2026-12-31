"""Arithmetic said in everyday words, in all eight languages (RT2.1 calculator).

`arith.word_arithmetic` reads "a <operator word> b" ("7 더하기 6", "7 plus 6"). People more often say
"7하고 6 합치면 몇이야?", "8개씩 7줄이면 모두 몇 개야?", "7 rows of 8", "AとBを合わせると",
"每排8个，共7排", "8 рядов по 7", "7 filas de 8", "7 fileiras de 8". Those fell through to the model,
which cannot do one-digit facts (REL-13 RESULTS.md). This module reads them.

Rules:
- Only a question is read: a phrase in a statement ("3시간씩 2번 운동했어") is not a calculation.
- Nothing is read in a code request or a message containing code.
- Two numbers, one operation. Anything else (three numbers, two different operations) is not guessed.
- `ambiguous(q)` is a calculation request whose operation is not stated ("7이랑 6 계산해 줘"):
  the runtime asks back instead of choosing an operation.
- The value comes from `tools.evaluate`, an AST walk over integers and + - * / only; no code is run.

`parse(q)` -> (expression, value) or None.
"""
from __future__ import annotations

import re

from .tools import evaluate

N = r"(\d+)"
U_KO = r"\s*(?:[가-힣]{1,3})?"          # a counter or unit after a number: 개, 명, 줄, 상자, 마리, 원
U = r"\s*(?:[^\W\d_]{1,12}\s*)?"         # an optional word after a number (en/es/pt/ru unit or noun)
U_CJK = r"\s*(?:[一-龥ぁ-んァ-ヶー]{0,3})?"

# (pattern, operator, order): order "ab" takes the numbers as written, "ba" reverses them.
_RULES: list[tuple[str, str, str]] = [
    # ---- ko
    (N + U_KO + r"\s*(?:하고|이랑|랑|와|과)\s*" + N + U_KO + r"\s*(?:을|를)?\s*(?:합치|합하|더하|합친|더한)", "+", "ab"),
    (N + U_KO + r"\s*에\s*" + N + U_KO + r"\s*(?:을|를)?\s*(?:더\s*(?:하|생기|받|주|사|넣|오|들어오)|더하|보태)", "+", "ab"),
    (N + U_KO + r"\s*에서\s*" + N + U_KO + r"\s*(?:을|를)?\s*(?:빼|뺀|덜)", "-", "ab"),
    (N + U_KO + r"\s*(?:을|를)\s*" + N + U_KO + r"\s*에서\s*(?:빼|뺀)", "-", "ba"),
    (N + U_KO + r"\s*(?:중에|중에서|가운데)\s*" + N + U_KO + r"\s*(?:을|를)?\s*(?:먹|쓰|썼|주|줬|팔|잃|빼|가져|버리)", "-", "ab"),
    (N + U_KO + r"\s*씩\s*" + N + U_KO, "*", "ab"),
    (N + U_KO + r"\s*(?:하고|이랑|랑|와|과)\s*" + N + U_KO + r"\s*(?:을|를)?\s*곱", "*", "ab"),
    (N + U_KO + r"\s*의\s*" + N + r"\s*배", "*", "ab"),
    (N + U_KO + r"\s*(?:을|를)\s*" + N + r"\s*번\s*더하", "*", "ab"),
    (N + U_KO + r"\s*(?:을|를)?\s*" + N + U_KO + r"\s*(?:으로|로|이서|이|가)\s*(?:똑같이\s*|공평하게\s*)?(?:나누|나눠|나눈|노나)", "/", "ab"),
    # ---- en
    (r"\b(?:add|sum)\s+" + N + r"\s+and\s+" + N, "+", "ab"),
    (r"\b(?:put|add)\s+" + N + U + r"\s*and\s+" + N + U + r"\s*together", "+", "ab"),
    (r"\b" + N + U + r"\s*and\s+" + N + U + r"\s*(?:together|in total|altogether|combined)", "+", "ab"),
    (r"\b(?:sum|total) of\s+" + N + r"\s+and\s+" + N, "+", "ab"),
    (r"\bsubtract\s+" + N + r"\s+from\s+" + N, "-", "ba"),
    (r"\btake\s+" + N + U + r"\s*(?:away\s+)?from\s+" + N, "-", "ba"),
    (r"\b" + N + U + r"\s*take away\s+" + N, "-", "ab"),
    (r"\b" + N + r"\s+(?:rows|groups|boxes|bags|packs|sets|stacks|teams|plates|baskets|lines)\s+of\s+" + N, "*", "ab"),
    (r"\bmultiply\s+" + N + r"\s+(?:by|and)\s+" + N, "*", "ab"),
    (r"\bproduct of\s+" + N + r"\s+and\s+" + N, "*", "ab"),
    (r"\bdivide\s+" + N + r"\s+by\s+" + N, "/", "ab"),
    (r"\b" + N + U + r"\s*(?:split|shared|divided)\s+(?:equally\s+|evenly\s+)?(?:among|between|by)\s+" + N, "/", "ab"),
    # ---- ja
    (N + U_CJK + r"\s*と\s*" + N + U_CJK + r"\s*を?\s*(?:合わせ|あわせ|足|た(?:す|し|して))", "+", "ab"),
    (N + U_CJK + r"\s*に\s*" + N + U_CJK + r"\s*を?\s*(?:足|た(?:す|し)|加え)", "+", "ab"),
    (N + U_CJK + r"\s*から\s*" + N + U_CJK + r"\s*を?\s*(?:引|ひ(?:く|い))", "-", "ab"),
    (N + U_CJK + r"\s*ずつ\s*" + N + U_CJK, "*", "ab"),
    (N + r"\s*(?:かける|掛ける|×)\s*" + N, "*", "ab"),
    (N + U_CJK + r"\s*に\s*" + N + r"\s*を?\s*(?:掛け|かけ)", "*", "ab"),
    (N + U_CJK + r"\s*の\s*" + N + r"\s*倍", "*", "ab"),
    (N + U_CJK + r"\s*を\s*" + N + U_CJK + r"\s*で\s*(?:割|わ(?:る|っ)|分け)", "/", "ab"),
    (N + r"\s*(?:たす|足す)\s*" + N, "+", "ab"),
    (N + r"\s*(?:ひく|引く)\s*" + N, "-", "ab"),
    (N + r"\s*(?:わる|割る)\s*" + N, "/", "ab"),
    # ---- zh (Hans / Hant)
    (N + U_CJK + r"\s*(?:和|跟|与|與|加)\s*" + N + U_CJK + r"\s*(?:加起来|加起來|加在一起|合起来|合起來|相加|一共|总共|總共)", "+", "ab"),
    (r"(?:从|從)\s*" + N + U_CJK + r"\s*(?:里|裡|中)?\s*(?:减去|減去|拿走|去掉)\s*" + N, "-", "ab"),
    (r"每\s*(?:行|排|组|組|盒|袋|箱|人|列)\s*" + N + U_CJK + r"[，,、\s]*(?:有|共|一共|总共|總共)?\s*" + N + r"\s*(?:行|排|组|組|盒|袋|箱|人|列)", "*", "ab"),
    (N + U_CJK + r"\s*(?:一|每)\s*(?:行|排|组|組|盒|袋|箱)[，,、\s]*" + N + r"\s*(?:行|排|组|組|盒|袋|箱)", "*", "ab"),
    (N + U_CJK + r"\s*的\s*" + N + r"\s*倍", "*", "ab"),
    (N + U_CJK + r"\s*(?:平均)?(?:分给|分給|分成)\s*" + N, "/", "ab"),
    # ---- ru
    (r"\bсложи\S*\s+" + N + r"\s+и\s+" + N, "+", "ab"),
    (r"\bсумм\S*\s+" + N + r"\s+и\s+" + N, "+", "ab"),
    (r"\b" + N + U + r"\s*и\s+" + N + U + r"\s*вместе", "+", "ab"),
    (r"\bиз\s+" + N + U + r"\s*(?:вычесть|вычти|отнять|отними|убрать|убери)\s+" + N, "-", "ab"),
    (r"\b(?:вычесть|вычти|отними|отнять)\s+" + N + r"\s+из\s+" + N, "-", "ba"),
    (r"\b" + N + r"\s+(?:рядов|ряда|ряд|коробок|коробки|пакетов|пакета|групп|группы|корзин|ящиков|ящика|тарелок|наборов)\s+по\s+" + N, "*", "ab"),
    (r"\bумнож\S*\s+" + N + r"\s+на\s+" + N, "*", "ab"),
    (r"\bпроизведени\S*\s+" + N + r"\s+и\s+" + N, "*", "ab"),
    (r"\b(?:раздели|разделить|подели|поделить)\s+" + N + U + r"\s*(?:поровну\s+)?(?:на|между)\s+" + N, "/", "ab"),
    # ---- es
    (r"\bsum(?:a|ar|e)\s+" + N + r"\s+y\s+" + N, "+", "ab"),
    (r"\bla suma de\s+" + N + r"\s+y\s+" + N, "+", "ab"),
    (r"\b" + N + U + r"\s*y\s+" + N + U + r"\s*juntos", "+", "ab"),
    (r"\b(?:resta|restar|quita|quitar)\s+" + N + r"\s+(?:de|a)\s+" + N, "-", "ba"),
    (r"\b" + N + r"\s+(?:filas|cajas|grupos|bolsas|paquetes|equipos|platos|cestas)\s+de\s+" + N, "*", "ab"),
    (r"\bmultiplica\S*\s+" + N + r"\s+(?:por|y)\s+" + N, "*", "ab"),
    (r"\bel producto de\s+" + N + r"\s+y\s+" + N, "*", "ab"),
    (r"(?:^|[:：¿]\s*)" + N + r"\s+por\s+" + N + r"\s*[?=]?\s*$", "*", "ab"),   # "12 por 12" as the whole request (alone "por" is too common)
    (r"\b(?:divide|dividir|reparte|repartir)\s+" + N + U + r"\s*(?:entre|por|en)\s+" + N, "/", "ab"),
    # ---- pt
    (r"\b(?:some|somar|soma)\s+" + N + r"\s+e\s+" + N, "+", "ab"),
    (r"\ba soma de\s+" + N + r"\s+e\s+" + N, "+", "ab"),
    (r"\b" + N + U + r"\s*e\s+" + N + U + r"\s*juntos", "+", "ab"),
    (r"\b(?:subtraia|subtrair|tire|tirar)\s+" + N + r"\s+de\s+" + N, "-", "ba"),
    (r"\b" + N + r"\s+(?:fileiras|filas|caixas|grupos|sacos|pacotes|equipes|pratos|cestas)\s+de\s+" + N, "*", "ab"),
    (r"\bmultipli(?:que|car)\s+" + N + r"\s+(?:por|e)\s+" + N, "*", "ab"),
    (r"\bo produto de\s+" + N + r"\s+e\s+" + N, "*", "ab"),
    (r"\b(?:divida|dividir|reparta|repartir)\s+" + N + U + r"\s*(?:por|entre|em)\s+" + N, "/", "ab"),
]
RULES = [(re.compile(p, re.I), op, order) for p, op, order in _RULES]

# A question about a quantity, in each language: only questions are read.
QUESTION = re.compile(
    r"[?？]|몇|얼마|되(?:지|나|니|냐|는지)|계산|"
    r"\b(?:how (?:many|much)|what(?:'s| is)|calculate|compute)\b|"
    r"いくつ|何個|何人|何本|何枚|いくら|計算|"
    r"多少|几|幾|计算|計算|"
    r"сколько|чему равн|посчитай|"
    r"cu[aá]nt[oa]s?|calcula|quant[oa]s?|calcule", re.I)

CODE = re.compile(r"```|\bdef\s|\bprint\(|\breturn\b|\bfunction\b|\bfor\s+\w+\s+in\b|파이썬|함수|코드|Python|JavaScript|"
                  r"コード|関数|代码|代碼|函数|函數|код|функци|código|função|función", re.I)

# A request to calculate with two numbers but no operation.
_CALC_VERB = re.compile(r"계산\s*(?:해|좀|하면|부탁)|\bcalculate\b|\bcompute\b|計算して|計算してください|计算|計算一下|"
                        r"посчитай|вычисли|\bcalcula\b|\bcalcule\b", re.I)
_PAIR_ONLY = re.compile(N + r"\s*(?:[가-힣]{0,2})?\s*(?:하고|이랑|랑|와|과|and|と|和|跟|и|y|e)\s*" + N + r"\s*(?:[가-힣]{0,2})?"
                        r"\s*(?:(?:이|이면|면|을|를|은|는|으로|로)\s*)?(?:몇이야|얼마야|뭐야|뭐가 돼|어떻게 돼|\?|？|$)", re.I)
_OP_WORD = re.compile(r"[+\-*/×÷]|더하|빼|곱|나누|합|씩|배|plus|minus|times|divid|multipl|add|subtract|sum|product|"
                      r"足|た(?:す|し)|引|ひ(?:く|い)|掛|かけ|割|わる|倍|ずつ|合わせ|加|减|減|乘|除|倍|"
                      r"плюс|минус|умнож|раздел|слож|вычт|вычес|más|menos|por|mais|vezes|dividid|suma|soma|resta", re.I)


def _numbers(q: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", q)


_BARE = re.compile(r"^\s*¿?\s*\d+\s+por\s+\d+\s*[?=]?\s*$", re.I)   # "12 por 12": the whole message is the calculation


def parse(q: str):
    """(expression, value) of a calculation asked for in everyday words, or None."""
    from .outputmode import exact_kind
    if not q or CODE.search(q) or not (QUESTION.search(q) or _BARE.match(q) or exact_kind(q) in ("number", "only")):
        return None
    nums = _numbers(q)
    if len(nums) != 2:
        return None
    hits = []
    for rx, op, order in RULES:
        m = rx.search(q)
        if m:
            a, b = (m.group(1), m.group(2)) if order == "ab" else (m.group(2), m.group(1))
            hits.append((a, op, b))
    if not hits or len({h[1] for h in hits}) > 1:
        return None   # nothing read, or two readings that disagree: not guessed
    a, op, b = hits[0]
    if op == "/" and int(b) == 0:
        return None
    expr = f"{a} {op} {b}"
    v = evaluate(expr)
    return None if v is None else (expr, v)


def ambiguous(q: str) -> bool:
    """Two numbers to calculate with and no operation stated: ask back, do not choose."""
    if not q or CODE.search(q) or len(_numbers(q)) != 2 or _OP_WORD.search(q):
        return False
    return bool(_CALC_VERB.search(q) or (_PAIR_ONLY.search(q.strip()) and len(q) <= 30))


ASK = {
    "ko": "두 수로 어떤 계산을 할까? 더하기, 빼기, 곱하기, 나누기 중에 알려 줘.",
    "en": "Which calculation do you mean with those two numbers: add, subtract, multiply or divide?",
    "ja": "その2つの数でどの計算をする? 足し算、引き算、かけ算、割り算のどれか教えて。",
    "zh-Hans": "这两个数要做哪种运算？加、减、乘还是除？",
    "zh-Hant": "這兩個數要做哪種運算？加、減、乘還是除？",
    "ru": "Какое действие сделать с этими числами: сложить, вычесть, умножить или разделить?",
    "es": "¿Qué operación quieres con esos dos números: sumar, restar, multiplicar o dividir?",
    "pt": "Qual operação você quer com esses dois números: somar, subtrair, multiplicar ou dividir?",
}


PLAIN = {"ko": "답은 {v}{ya}.", "en": "The answer is {v}.", "ja": "答えは{v}です。", "zh-Hans": "答案是{v}。", "zh-Hant": "答案是{v}。",
         "ru": "Ответ: {v}.", "es": "La respuesta es {v}.", "pt": "A resposta é {v}."}
# Words that name an operation in one Latin-script language only: a short calculation such as "12 por 12" or
# "12 vezes 12" has too few words for language detection, which then answers in English.
_LATIN_OPS = {"es": {"por", "más", "mas", "suma", "sumar", "resta", "restar", "multiplica", "divide", "entre", "cuánto", "cuanto",
                     "cuántos", "cuantos", "filas", "cajas"},
              "pt": {"vezes", "mais", "some", "somar", "subtraia", "subtrair", "multiplique", "divida", "quanto", "quantos",
                     "fileiras", "caixas"},
              "en": {"plus", "minus", "times", "divided", "multiplied", "how", "what"}}


def calc_lang(q: str):
    """es / pt / en when the operation words of the request belong to that language alone; None otherwise."""
    words = set(re.findall(r"[a-záéíóúâêôãõç]+", (q or "").lower()))
    hit = [lg for lg, ws in _LATIN_OPS.items() if words & ws]
    return hit[0] if len(hit) == 1 else None


LEVELS = ("basic", "words", "off")   # basic: symbols and "a <word> b" (the RT2 calculator); words: + everyday words, + ask back (RT2.1)


def _batchim(v: str) -> bool:
    """Whether the Korean reading of the number ends in a consonant: 56 (오십육) -> 이야, 42 (사십이) -> 야."""
    d = re.sub(r"\D", "", v.split(".")[-1]) or "0"
    if d.strip("0") == "" or d.endswith("0"):
        return True            # 영, 십, 백, 천, 만
    return d[-1] not in "2459"   # 이, 사, 오, 구 end in a vowel


def voice(v, lang: str, q: str = "", plain: bool = False) -> str:
    """The calculator's sentence: "계산하면 42다냥 :3" by default; the bare number when only the number is
    asked for; a plain sentence when a plain tone is asked for."""
    from .arith import calc_text
    from .engine import EN_CALC, ML_CALC
    from .outputmode import exact_kind
    v = str(v)
    if exact_kind(q) in ("number", "only"):
        return v
    if plain:
        return PLAIN.get(lang, PLAIN["en"]).format(v=v, ya="이야" if _batchim(v) else "야")
    return calc_text(v) if lang == "ko" else (EN_CALC if lang == "en" else ML_CALC.get(lang, EN_CALC)).format(v=v)


def calc_reply(q: str, lang: str, plain: bool = False, level: str = "words"):
    """(reply, info) when the runtime's calculator answers q, else None. info: {"detail", "expr", "value"}.
    "basic" reproduces the RT2 calculator (symbols, "a <word> b"); "words" adds everyday words and asks back
    when the operation is not stated."""
    if level == "off" or not q:
        return None
    if level == "words":
        from .outputmode import exact_kind
        if CODE.search(q) or exact_kind(q) in ("code", "json", "translate"):
            return None   # "파이썬으로 3 곱하기 4를 출력하는 코드": a program or a translation, not a calculation (RT2 answered it)
    from hgai_core import calculator_reply
    from .arith import word_arithmetic
    c = calculator_reply(q)
    if c is not None:
        m = re.search(r"계산하면\s*(.+?)다냥", c)
        if not m:
            return c, {"detail": "calculator", "expr": None, "value": None}
        return voice(m.group(1), lang, q, plain), {"detail": "calculator", "expr": None, "value": m.group(1)}
    v = word_arithmetic(q)
    if v is not None:
        return voice(v, lang, q, plain), {"detail": "calculator-words", "expr": None, "value": v}
    if level != "words":
        return None
    p = parse(q)
    if p is not None:
        return voice(p[1], lang, q, plain), {"detail": "calculator-natural", "expr": p[0], "value": p[1]}
    if ambiguous(q):
        return ASK.get(lang, ASK["en"]), {"detail": "calculator-ask", "expr": None, "value": None}
    return None

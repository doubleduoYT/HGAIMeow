"""Requests that switch the cat style off: exact output (a number only, JSON only, code only,
a translation) and a plain tone the user asked for ("앞으로는 고양이 말투 말고 평범하게").

Hybrid applies them to its own rule, card and fallback text (decat); Guarded only to its own
abstention message. Raw and Guarded never rewrite the model's reply: whether the model follows
such a request is measured, not hidden.
"""
from __future__ import annotations

import re

_EXACT = {
    "number": r"숫자(?:로|만)\s*(?:만\s*)?(?:답|대답|출력|말해)|숫자만|답만\s*숫자|\bonly the number\b|\bjust the number\b|"
              r"\bnumber only\b|\banswer with (?:a|the|only the) number\b|数字だけ|数字のみ|只(?:回答|输出|輸出|写|寫)?数字|"
              r"只(?:回答|输出|輸出)?數字|только числ|s[oó]lo (?:con )?el número|apenas (?:com )?o número|só (?:com )?o número",
    "json": r"JSON\s*(?:만|으로만|형식으로만|only)|\bonly (?:output |return )?(?:valid )?JSON\b|JSONだけ|只(?:输出|輸出)\s*JSON|"
            r"только JSON|solo JSON|apenas JSON",
    "code": r"코드만|\bcode only\b|\bonly (?:the )?code\b|コードだけ|只(?:要|给|給)?(?:代码|代碼)|только код|solo el código|"
            r"apenas o código|"
            # a request to write code: the answer is code, not chat
            r"(?:파이썬|Python|자바스크립트|JavaScript)\s*(?:으로|로)?\s*.*코드\s*(?:를|좀)?\s*(?:써|짜|작성)|"
            r"\bwrite (?:a |some )?(?:Python|JavaScript|C#|Java|C\+\+)? ?(?:code|function|script|program)\b|"
            r"(?:Python|JavaScript)(?:の)?コードを書いて|(?:写|寫)一段.*(?:代码|代碼|程式碼)|"
            r"(?:напиши|составь) (?:код|функцию|программу)|escribe (?:un )?código|escreva (?:um )?código",
    "translate": r"번역해|번역만|\btranslate\b|翻訳して|翻译|翻譯|переведи|traduce|traduza|"
                 # "how do you say X in <language>", "put this into <language>", per language
                 r"(?:영어|한국어|일본어|중국어|번체|간체|러시아어|스페인어|포르투갈어)로.{0,30}(?:뭐라고|어떻게 말|바꿔|옮겨)|"
                 r"뭐라고\s*해.*(?:영어|한국어|일본어|중국어|러시아어|스페인어|포르투갈어)|"
                 r"(?:\b(?:say|put (?:this|it) into)\b.*|[\"“«'].+[\"”»']\s+in\s+)(?:English|Korean|Japanese|(?:Simplified |Traditional )?Chinese|Russian|Spanish|Portuguese)\b|"
                 r"(?:英語|韓国語|日本語|中国語|簡体字中国語|繁体字中国語|ロシア語|スペイン語|ポルトガル語)(?:で何と|にして|に訳)|"
                 r"(?:用|翻成|翻译成|翻譯成)(?:英|韩|韓|日|俄|西班牙|葡萄牙|中|繁体中|繁體中|简体中|簡體中)?(?:语|語|文)|怎么说|怎麼說|"
                 r"по-(?:английски|корейски|японски|китайски|русски|испански|португальски)|"
                 r"c[oó]mo se dice|como se diz|traduzir|traducir",
    # "say X and nothing else": the answer is exactly what was asked for, in every language
    "only": r"mais nada|(?:만|라고만)\s*(?:답|대답|출력|말|써|적어)|설명\s*없이|\bnothing else\b|\bno explanation\b|"
            r"\bjust (?:say|write|reply|answer|output|return)\b|\b(?:say|write|reply|answer|output|return) only\b|"
            r"とだけ|だけ(?:を)?(?:答え|書い|言っ|出力)|説明(?:は)?(?:不要|なし|しないで)|只(?:回答|说|說|写|寫|输出|輸出|返回)|"
            r"不要(?:解释|解釋)|больше ничего|без объяснений|только (?:ответ|напиши|скажи|выведи)|nada más|sin explicaci|"
            r"solo (?:responde|escribe|di|devuelve)|nada mais|sem explica|apenas (?:responda|escreva|diga|devolva)|"
            r"só (?:responda|escreva|diga)",
}
_EXACT_RE = {k: re.compile(v, re.I) for k, v in _EXACT.items()}
# A plain tone is asked for in two ways: naming the cat voice and turning it down, or naming a normal
# voice and asking to speak in it. Built from those parts, so new wordings are covered too.
_CAT_VOICE = (r"(?:(?<![그마])냥(?!이|펀치)[냥체]*(?:\s*(?:소리|말투|체|어투))?|(?:고양이|냥이)\s*(?:말투|어투|체|흉내|소리|컨셉|처럼\s*(?:말|얘기|이야기|대답|답))"
              r"|야옹\S{0,3})")
_NO = (r"(?:말고|말아|마(?=$|[\s.!?~]|세요|요)|말(?=$|[\s.!?~])|금지|그만|빼|뺀|떼|없이|싫|별로|질려|집어치|안\s*(?:했으면|붙|써|쓰|하면)"
       r"|(?:하|붙이|쓰|거리|넣|내)지\s*(?:는\s*)?(?:말|마|않))")
_SAY = r"(?:말(?!투)|답|대답|얘기|이야기|설명|해\s*(?:줘|줄|주|봐)|하자|해(?=$|[\s.!?~])|바꿔|바꾸|부탁|써\s*(?:줘|주))"
PLAIN_ON = re.compile(
    _CAT_VOICE + r"\s*(?:은|는|을|를|이|가|좀|도|거리)?.{0,6}?" + _NO + r"|"
    r"(?:일반|평범|보통|평소|격식|정중|딱딱|진지)\S*(?:\s*(?:있는|갖춘|차린))?\s*(?:말투|어투|문체|톤)|"
    r"(?:평범하게|평소처럼|평소대로|정상적으로|격식\s*있게|정중하게|사람처럼|존댓말로(?:만)?|존대로)\s*(?:\S+\s+){0,3}?" + _SAY + r"(?!\s*(?:알려|추천|쓰는)|하는)|"
    r"존댓말로만|"
    r"\b(?:no|no more|without|stop|quit|drop|skip|lose|cut|turn off|don'?t (?:use|do)|enough) (?:the |that |your |with (?:the |that )?)?(?:meow(?:s|ing)?|(?:cat|kitty)[- ](?:voice|talk|speak|style|words?|tone|act|thing|persona))\b|"
    r"\bdon'?t meow\b|"
    r"\bplain(?:ly| tone| style| voice)\b|\b(?:speak|talk|answer|reply|write)\b.{0,12}\b(?:normally|formally|like a (?:normal |regular |real )?(?:human|person)|"
    r"(?:in|with) a (?:normal|formal|regular|neutral) (?:tone|voice|way|style))\b|"
    r"普通に話して|猫語(?:は)?(?:やめ|なし)|正常(?:地)?说话|正常(?:地)?說話|不要(?:用)?猫|без мяу|говори обычно|sin miau|habla normal|sem miau|fale normalmente", re.I)
PLAIN_OFF = re.compile(r"다시\s*(?:고양이|냥)\s*(?:말투|체)|냥체\s*(?:로|다시)|(?:고양이|냥)\s*말투로\s*(?:해|말)|"
                       r"(?<!no )(?<!more )(?<!stop )(?<!the )\b(?:cat|meow) (?:voice|style|talk) (?:again|back|please)\b|\bmeow again\b", re.I)


_REQUEST_WORDS = re.compile(
    r"(?:앞으로|지금|이제|오늘)(?:부터)?(?:는|은)?|제발|그냥|좀|그리고|이모티콘(?:이랑|하고|도|은|을)?|진지하게|편하게|정중하게|제대로|"
    r"(?:대답|답변|답|말|얘기|이야기|설명)(?:을|만|해|하)*\s*(?:들어)?|들어|해\s*|주(?:세요|실래요|시겠어요|면)|줘(?:요|라)?|줄래(?:요)?|"
    r"부탁(?:해요?|드려요|합니다)?|(?:으)?로만?|싫어|별로야?|있는|하고|please|stop|no|talk|from now on|now|just|answer|reply|talk|speak|to me|in|with|a|and|can|could|you|me", re.I)


def split_plain(q: str) -> str | None:
    """The question that came with a plain-tone request ("일반적인 말투로 설명해 줘. 바닷물은 왜 짜?" ->
    "바닷물은 왜 짜?"), or None when the message is only the request."""
    if not PLAIN_ON.search(q or ""):
        return None
    parts = [p for p in re.split(r"(?<=[.!?。！？])\s*", q) if p.strip()]
    rest = " ".join(p for p in parts if not PLAIN_ON.search(p)).strip()
    if len(re.findall(r"[^\W\d_]", _REQUEST_WORDS.sub(" ", rest))) >= 3:
        return rest
    left = _REQUEST_WORDS.sub(" ", PLAIN_ON.sub(" ", q))
    # the question shares its sentence with the request: answer the whole message
    return q if len(re.findall(r"[^\W\d_]", left)) >= 4 else None


def exact_kind(q: str) -> str | None:
    for k, r in _EXACT_RE.items():
        if r.search(q or ""):
            return k
    return None


def plain_request(q: str) -> bool | None:
    """True: the user asks for a plain tone from now on; False: the cat style back; None: neither."""
    if PLAIN_OFF.search(q or ""):
        return False
    if PLAIN_ON.search(q or ""):
        return True
    return None


_EMOTE = re.compile(r"\s*(?:«:3»|>:3|[:;]-?[3DPpwW](?![A-Za-z0-9])|[-^>;TQ][wWoO][-^<;TQ]|OwO|UwU|owo|uwu|x3|=\^\.\^=|"
                    r"\(=\^･ω･\^=\))")
_CAT_WORDS = re.compile(r"[,，、]?\s*(?:meow|miau|мяу|にゃ(?:ん|ー|あ)?|喵[～~]?)(?=[\s.,!?。！？…，、]|$)[,，]?", re.I)


def _sounds(t: str) -> str:
    """Without stage actions and meows: "(꾹꾹이) 고로롱~ 쉬어도 돼." -> "쉬어도 돼." """
    from .persona import EXTRA, LEXICON
    ko = LEXICON["ko"]
    acts = sorted([*ko["action"], *EXTRA["ko"]["action"]], key=len, reverse=True)
    t = re.sub(r"\s*\((?:" + "|".join(map(re.escape, acts)) + r")\)\s*", " ", t)
    snd = sorted([*ko["sound"], *ko["purr"]], key=len, reverse=True)
    return re.sub(r"(?<![가-힣])(?:" + "|".join(map(re.escape, snd)) + r")(?![가-힣])[.,!?~…]*\s*", "", t).strip()


def decat(text: str, lang: str) -> str:
    """Remove the cat style from Hybrid's own text (rule, card, fallback): 냥 endings, cat
    words, emoticons. Content is kept as is."""
    t = _EMOTE.sub("", text or "")
    if lang == "ko":
        t = re.sub(r"^냥[?!~.]*\s*", "", t)
        t = re.sub(r"다냥", "다", t)
        t = re.sub(r"(?<=[가-힣])냥(?=[\s.,!?~]|$)", "", t)
        bare = _sounds(t)
        t = bare if len(re.findall(r"[가-힣A-Za-z0-9]", bare)) >= 2 else t
    else:
        t = _CAT_WORDS.sub("", t)
        t = re.sub(r"にゃ(?=[。！？、]|$)", "", t)
    t = re.sub(r"\s+([.,!?。！？])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def number_only(text: str) -> str | None:
    """The single result number of a calculator reply ("계산하면 42다냥 :3" -> "42")."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", _EMOTE.sub("", text or ""))
    return nums[-1] if nums else None

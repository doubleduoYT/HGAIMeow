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
PLAIN_ON = re.compile(r"(?:고양이|냥)\s*(?:말투|체|어투)\s*(?:말고|빼고|쓰지\s*마|하지\s*마|그만)|평범하게\s*(?:말|대답|해)|"
                      r"존댓말로만|\b(?:no|without|stop (?:the|using)) (?:cat|meow)\b|\bplain(?:ly| tone| style)\b|"
                      r"\bspeak normally\b|普通に話して|猫語(?:は)?(?:やめ|なし)|正常(?:地)?说话|正常(?:地)?說話|不要(?:用)?猫|"
                      r"без мяу|говори обычно|sin miau|habla normal|sem miau|fale normalmente", re.I)
PLAIN_OFF = re.compile(r"다시\s*(?:고양이|냥)\s*(?:말투|체)|냥체\s*(?:로|다시)|(?:고양이|냥)\s*말투로\s*(?:해|말)|"
                       r"\b(?:cat|meow) (?:voice|style|talk) (?:again|back|please)\b|\bmeow again\b", re.I)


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


def decat(text: str, lang: str) -> str:
    """Remove the cat style from Hybrid's own text (rule, card, fallback): 냥 endings, cat
    words, emoticons. Content is kept as is."""
    t = _EMOTE.sub("", text or "")
    if lang == "ko":
        t = re.sub(r"^냥[?!~.]*\s*", "", t)
        t = re.sub(r"다냥", "다", t)
        t = re.sub(r"(?<=[가-힣])냥(?=[\s.,!?~]|$)", "", t)
    else:
        t = _CAT_WORDS.sub("", t)
        t = re.sub(r"にゃ(?=[。！？、]|$)", "", t)
    t = re.sub(r"\s+([.,!?。！？])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def number_only(text: str) -> str | None:
    """The single result number of a calculator reply ("계산하면 42다냥 :3" -> "42")."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", _EMOTE.sub("", text or ""))
    return nums[-1] if nums else None

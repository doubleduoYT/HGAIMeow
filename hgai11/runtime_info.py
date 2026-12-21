"""Classify failed Guarded turns for fallback wording only."""
import re
from .checks import is_info_question
from .identity import intent

_SOCIAL = re.compile(
    r"너는 누구|넌 누구|뭐 먹을|\bwho are you\b|何を食べよう|何して遊|あなたは誰|"
    r"你是[谁誰]|吃什[么麼]好|как дела|кто ты|что мне|"
    r"\b(?:quién eres|quem é você|qué me recomiendas|o que devo|qué debo)\b", re.I)
_FACT = re.compile(
    r"몇\s*(?:일|마리|분|초|주|달|시간)|\b(?:define|tell me (?:about|the))\b|"
    r"どこ|いつですか|誰|何(?:本|日|人|年|個|時|ですか)|とは[？?]|なぜ|の名前を教えて|"
    r"哪[里裡儿兒一個个國国]|多少|[几幾][条條天年个個人]|是(?:什[么麼]|啥)|[谁誰]|[为為]什[么麼]|"
    r"\b(?:како[йея]|какие|сколько|где|когда|почему|кто|что такое|это что|что это(?:\s+(?:за|значит))?|назови|"
    r"cuál(?:es)?|cuánt[oa]s?|quién(?:es)?|dónde|cuándo|qué (?:es|son|color|ciudad)|"
    r"(?:é|são)\s+(?:o\s+)?qu[eê](?=\s*(?:[?!.]|$))|qual|quais|quant[oa]s?|quem|onde|quando|que (?:é|são|cidade)|"
    r"(?:dime|diga) (?:la|el|a|o))\b", re.I)


def runtime_info_question(prompt: str, lang: str) -> bool:
    # A failed self-introduction is not missing evidence about the outside world.
    # The same holds for "who made you": the developer is a known fact, not missing data.
    if (intent(prompt, lang) or "").startswith("who_"):
        return False
    if re.search(r"\d\s*(?:[+×*/÷−-]|더하기|빼기|곱하기|나누기|plus|minus|times)\s*\d", prompt, re.I):
        return False
    return not _SOCIAL.search(prompt) and (is_info_question(prompt) or bool(_FACT.search(prompt)))

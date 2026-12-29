"""What a message asks of the conversation, beyond its own answer (RT2).

- language_request(q): an explicit request to answer in a language ("이제부터 영어로 답해 줘",
  "Can you reply in Korean from now on?", "以后请用中文回答我"). The runtime keeps the
  requested language for later turns and checks replies against it, not against the
  language the question happens to be written in.
- creative_request(q): a story, poem, tale or role-play. Its reply invents on purpose, so the
  topic-overlap and invented-name heuristics do not apply; form, language, repetition and
  word-salad checks still do.
- identity facts: names confirmed in data/identity/identity.json (HGSoft's projects, the game
  CUNeural plays, ...) are not invented names when the question is about them, and a reply
  that calls one of them an AI model contradicts those facts.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- language requests
# Names of each answer language, in the eight languages the runtime speaks.
_LANG_NAMES = {
    "ko": r"한국어|한국말|한글로|korean|韓国語|韓国の言葉|韩语|韓語|韩文|韓文|корейск\w*|по-корейски|coreano",
    "en": r"영어|english|英語|英语|英文|англий\w*|по-английски|ingl[eé]s|ingl[eê]s",
    "ja": r"일본어|일본말|japanese|日本語|日语|日語|японск\w*|по-японски|japon[eé]s|japon[eê]s",
    "zh": r"중국어|중국말|chinese|mandarin|中国語|中文|汉语|漢語|华语|華語|普通话|普通話|китайск\w*|по-китайски|chino|chin[eê]s",
    "ru": r"러시아어|러시아말|russian|ロシア語|俄语|俄語|русск\w*|по-русски|ruso|russo",
    "es": r"스페인어|spanish|スペイン語|西班牙语|西班牙語|испанск\w*|по-испански|espa[ñn]ol|espanhol",
    "pt": r"포르투갈어|portuguese|ポルトガル語|葡萄牙语|葡萄牙語|португальск\w*|по-португальски|portugu[eé]s|portugu[eê]s",
}
_TRAD = re.compile(r"번체|繁體|繁体|traditional|正體|台灣|臺灣|香港|традицион", re.I)
_ANY_NAME = "|".join(f"(?:{v})" for v in _LANG_NAMES.values())
# The request verbs: answer / reply / talk / speak / chat / switch, in each language.
_SWITCH = [
    r"(?:{n})\s*(?:으로|로)만?\s*(?:만\s*)?(?:답|대답|응답|대화|말|얘기|이야기|소통|바꿔|바꾸|해\s*줘|해\s*줄래|해\s*주세요|하자|해라|써\s*줄래)",
    r"\b(?:answer|reply|respond|talk|speak|chat|write|continue|text)\b[^.?!]{0,30}\bin\s+(?:{n})\b",
    r"\b(?:switch|change)\b[^.?!]{0,15}\b(?:to|into)\s+(?:{n})\b|\b(?:speak|use)\s+(?:{n})\b|\blet'?s\s+(?:talk|chat|speak)\s+in\s+(?:{n})\b",
    r"(?:{n})\s*(?:で|でも)\s*(?:答え|返事|返信|話|会話|お願い|しゃべ|喋|やり取り|続け)|(?:{n})\s*に\s*(?:切り替え|変え|して)",
    r"(?:用|說|说|讲|講|改用|换成|換成|改成|切换到|切換到|换到|換到)\s*(?:{n})\s*(?:回答|回复|回覆|答|说|說|讲|講|聊|交流|对话|對話|沟通|溝通|和我|跟我|吧|了)?",
    r"(?:отвеч|говор|пиш|общ|разговарив|ответ|продолж|давай)\w*[^.?!]{0,30}(?:по-(?:русски|английски|корейски|японски|китайски|испански|португальски)|на\s+(?:{n})(?:\s+языке)?)|переход\w*\s+на\s+(?:{n})",
    r"(?:respond|contest|habl|h[aá]blame|escrib|esc[rí]beme|segu|sig|cambi|resp[oó]ndeme|cont[eé]stame)\w*[^.?!]{0,30}\ben\s+(?:{n})\b|\bcambi\w*\s+al\s+(?:{n})",
    r"(?:respond|fal|escrev|segu|contin|mud|convers)\w*[^.?!]{0,30}\bem\s+(?:{n})\b|\bmud\w*\s+para\s+o\s+(?:{n})",
]
_SWITCH.append(r"(?:답|대답|답변|응답)(?:은|는|을|를)?\s*(?:{n})\s*(?:으로|로)|\b(?:answers?|replies|responses)\b[^.?!]{0,12}\bin\s+(?:{n})\b|"
               r"(?:回答|返事|返信|答え)(?:は|を)?\s*(?:{n})\s*で|(?:回答|回复|回覆)(?:请|請)?(?:用|使用)\s*(?:{n})|ответ\w*[^.?!]{0,12}(?:на\s+(?:{n})|по-\w+)|"
               r"respuestas?[^.?!]{0,12}\ben\s+(?:{n})\b|respostas?[^.?!]{0,12}\bem\s+(?:{n})\b")
_SWITCH_RE = [re.compile(p.replace("{n}", _ANY_NAME), re.I) for p in _SWITCH]
# A translation or a question about a word is not a change of the conversation's language.
_NOT_SWITCH = re.compile(r"번역|옮겨|뭐라고|어떻게\s*(?:말|써|읽|하)|무슨\s*뜻|translat|how (?:do|would) you say|what(?:'s| is| does)\b.{0,30}\bmean|"
                         r"翻訳|翻译|翻譯|翻成|何と言|怎么说|怎麼說|什么意思|什麼意思|перев[оеи]д|как сказать|что значит|"
                         r"tradu[cz]|c[oó]mo se dice|como se diz|qu[eé] significa|o que significa|[:：]\s*\S|[\"“「『]", re.I)


def language_request(q: str, qlang: str | None = None) -> str | None:
    """The answer language the user asks for from now on, or None. Chinese is answered in the
    variant the user writes (or names: 繁體/traditional); from another language, Simplified."""
    t = q or ""
    if not any(r.search(t) for r in _SWITCH_RE) or _NOT_SWITCH.search(t):
        return None
    found = []
    for lang, pat in _LANG_NAMES.items():
        m = re.search(pat, t, re.I)
        if m:
            found.append((m.start(), lang))
    if not found:
        return None
    lang = min(found)[1]
    if lang == "zh":
        if _TRAD.search(t) or qlang == "zh-Hant":
            return "zh-Hant"
        return "zh-Hans"
    return lang


# Reviewed acknowledgements, used only when every model attempt for the request was rejected.
LANG_ACK = {
    "ko": ("좋아, 이제부터 한국어로 말할게냥.", "좋아, 이제부터 한국어로 말할게."),
    "en": ("Sure, I'll answer in English from now on, meow.", "Sure, I'll answer in English from now on."),
    "ja": ("わかった、これからは日本語で話すにゃ。", "わかりました。これからは日本語で話します。"),
    "zh-Hans": ("好的，接下来我用中文回答你喵。", "好的，接下来我用中文回答你。"),
    "zh-Hant": ("好的，接下來我用中文回答你喵。", "好的，接下來我用中文回答你。"),
    "ru": ("Хорошо, дальше буду отвечать по-русски, мяу.", "Хорошо, дальше буду отвечать по-русски."),
    "es": ("Claro, a partir de ahora te respondo en español, miau.", "Claro, a partir de ahora te respondo en español."),
    "pt": ("Claro, a partir de agora respondo em português, miau.", "Claro, a partir de agora respondo em português."),
}

# ---------------------------------------------------------------- creative requests
_CREATIVE = re.compile(
    r"이야기\S{0,2}\s*(?:\S+\s+)?(?:써|지어|만들어|들려|해\s*줘|해\s*봐|해\s*줄래)|동화|우화|소설|시\s*(?:를|한\s*편|하나)?\s*(?:써|지어)|"
    r"짧은\s*(?:글|이야기)\s*(?:를|하나)?\s*(?:써|지어)|역할\s*극|롤\s*플레이|상황극|(?:인|인\s*것)\s*척\s*(?:해|하고)|"
    r"\b(?:story|stories|tale|fable|poem|poetry|haiku|limerick|fairy ?tale|role-?play|roleplay)\b|\bpretend\s+(?:to\s+be|you(?:'re| are))\b|\bmake up\b|"
    r"物語|お話|おはなし|童話|昔話|小説|詩を|俳句|ロールプレイ|なりきって|ふりをして|"
    r"故事|童话|童話|寓言|小说|小說|写一首|寫一首|作一首|诗歌|詩歌|角色扮演|扮演|假装你是|假裝你是|"
    r"истори\w*|сказк\w*|рассказ\w*\s+(?:о|про)|стих\w*|ролев\w*|притворись|представь,?\s+что\s+ты|сочини|"
    r"\bhistoria\b|\bcuento\w*|\bf[aá]bula|\bpoema\b|\bjuego de rol|\bfinge\b|\bimagina que eres|\binventa\b|"
    r"\bhist[oó]ria\b|\bconto\b|\bpoema\b|\bfinja\b|\bimagine que voc[eê]|\binvente\b|\brole-?play\b", re.I)
# "Tell me about the history of Rome" is not a creative request.
_NOT_CREATIVE = re.compile(r"역사|\bhistory\b|歴史|历史|歷史|истори\w*\s+(?:(?-i:[А-ЯЁ])|страны|города|мира|войны|науки)|historia de\b|hist[oó]ria d[aoe]s?\b(?!\s*(?:um|uma)\b)", re.I)


def creative_request(q: str) -> bool:
    t = q or ""
    return bool(_CREATIVE.search(t)) and not _NOT_CREATIVE.search(t)


# ---------------------------------------------------------------- confirmed identity facts
@lru_cache(maxsize=1)
def _facts() -> dict:
    return json.loads((BASE / "data" / "identity" / "identity.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def fact_text() -> str:
    """Every sentence identity.json and identity.py confirm, in one string."""
    from .identity import ANSWERS, PROJECTS
    parts = []

    def walk(x):
        if isinstance(x, str):
            parts.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                if not k.startswith("_") and k not in ("unknown", "source", "description_source"):
                    parts.append(k)
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    d = _facts()
    walk({k: v for k, v in d.items() if k not in ("unknown",)})
    for name in ("projects", "developer", "org", "service", "who_are_you", "who_made_you"):
        for texts in ANSWERS.get(name, {}).values():
            parts += list(texts)
    for _, (_, by_lang) in PROJECTS.items():
        for texts in (by_lang.values() if isinstance(by_lang, dict) else [by_lang]):
            parts += [texts] if isinstance(texts, str) else list(texts)
    return " ".join(parts)


# Names of things that are not AI models (projects, the game, the company, the developer).
_NOT_AI = ("Casualties: Unknown", "HigraOSe", "HigraOS", "CUNeural", "UniBlocks", "ArenaSaw", "HGSoft", "HG Company",
           "DoubDu", "Doubleduo", "덥듀", "Entry")


@lru_cache(maxsize=1)
def known_names() -> frozenset:
    """Proper names confirmed by identity.json (lower case), e.g. cuneural, casualties, ppo."""
    names = set(re.findall(r"\b[A-Z][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]*\b|\b[A-Z][a-z]+\b", " ".join(_NOT_AI) + " " + fact_text()))
    common = {"The", "It", "This", "That", "What", "When", "Which", "Who", "Anything", "Every", "Other", "Only", "So", "Es",
              "Eu", "Me", "Fui", "Soy", "Yo", "Ela", "Busca", "Por", "Pero", "Mas", "Nothing", "No", "Não", "Até", "Una", "Uma"}
    return frozenset(n.lower() for n in names if n not in common)


_FACT_TOPIC = re.compile(r"HigraOS|CUNeural|UniBlocks|ArenaSaw|Casualties|\bC\s*:\s*U\b|HGSoft|HG\s*Company|DoubDu|Doubleduo|덥듀|HGAI", re.I)


def about_identity_facts(q: str) -> bool:
    """The question names a project, the game, the company or the developer."""
    from .identity import intent
    if _FACT_TOPIC.search(q or ""):
        return True
    return any((intent(q, lg) or "") in ("projects", "developer", "org", "service") for lg in
               ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt"))


_AI_WORD = (r"(?:AI|A\.I\.|인공\s*지능|人工知能|人工智能|ИИ|IA)(?![A-Za-z])\s*(?:-\s*)?"
            r"(?:모델|model|assistant|어시스턴트|비서|챗봇|chat\s*bot|bot\b|モデル|アシスタント|チャットボット|模型|助手|机器人|機器人|"
            r"модел\w*|ассистент\w*|бот\w*|modelo|asistente|assistente|야|이야|이에요|예요|이다|다|입니다|です|だ|[.!。！,，]|$)")


def identity_contradiction(q: str, text: str) -> bool:
    """The reply calls a project, the game, the company or the developer an AI
    ("Casual는 AI 모델이다냥", "Casualties: Unknown is an AI model")."""
    t = text or ""
    for name in _NOT_AI:
        first = name.split()[0].rstrip(":")
        stems = {name, first} | ({first[:6]} if len(first) >= 8 else set())
        for s in stems:
            tail = r"[^\s.!?。！？,，]*" if s == first[:6] and s != first else r"(?![A-Za-z])[^\s.!?。！？,，A-Za-z]*"
            if not re.search(rf"(?<![A-Za-z]){re.escape(s)}" + (r"" if s == first[:6] and s != first else r"(?![A-Za-z])"), q or "", re.I):
                continue
            pat = (rf"(?<![A-Za-z]){re.escape(s)}{tail}\s*(?:\([^)]*\)\s*)?(?:은|는|이|가|란|이란|is|was|はは|は|とは|是|—|-|:|：)?\s*"
                   rf"(?:an?\s+|the\s+|un\s+|una\s+|um\s+|uma\s+|一个|一個|一款)?(?:[\w-]+\s+){{0,2}}?{_AI_WORD}")
            if re.search(pat, t, re.I):
                return True
    return False


# ---------------------------------------------------------------- tone requests
_CAT_ON = re.compile(
    r"냥체|냥냥체|고양이\s*(?:말투|처럼|같이|어투|모드)|냥이\s*말투|야옹(?:거려|하면서)|"
    r"\bcat\s*(?:voice|speak|talk|mode|style)\b|\b(?:like|as)\s+a\s+cat\b|\bmeows?\b|\bcatlike\b|\bnya\b|"
    r"猫語|猫っぽ|猫みたい|猫の(?:口調|話し方)|にゃんこ(?:語|口調)|にゃ(?:を|って)つけ|"
    r"猫语|猫語|猫咪的?(?:语气|語氣|口吻|方式)|像猫|像貓|喵(?:星人)?(?:语|語)|带(?:上)?喵|帶(?:上)?喵|"
    r"по-кошачьи|как\s+кошк|кошач\w+|мяук|"
    r"como\s+(?:una?\s+)?gat[ao]|maull|miau|"
    r"como\s+(?:uma?\s+)?gat[ao]|mia(?:r|ndo|u)", re.I)


def tone_request(q: str) -> bool:
    """A request about the tone itself: the cat voice on or off (outputmode.plain_request covers
    the plain tone; this adds the ways of asking for the cat voice)."""
    from .outputmode import plain_request
    if plain_request(q or "") is not None:
        return True
    t = q or ""
    return bool(_CAT_ON.search(t)) and bool(re.search(
        r"말해|말투|답해|대답|써|해\s*줘|해\s*줄래|켜|모드|talk|speak|answer|reply|use|be\b|put|add|switch|turn|"
        r"話して|答えて|して|つけて|说|說|回答|讲|講|用|加|говори|отвечай|давай|добавь|habla|responde|usa|pon|fala|responda|use|coloca", t, re.I))


# Projects whose purpose identity.json leaves unknown: a reply may name them as HGSoft projects by
# DoubDu, and must say the rest is not known (no "ArenaSaw is a fun game").
_UNDOCUMENTED = re.compile(r"uni\s*blocks?|arena\s*saw", re.I)
_NOT_KNOWN = re.compile(r"모르|확인된|확인할|정보가 없|자료가 없|알려진 게 없|추측|unknown|don't know|do not know|not sure|no (?:verified|confirmed)|"
                        r"haven't|can't say|won't guess|わから|わかりません|確認|資料|不知道|不清楚|没有确认|沒有確認|确认的|確認的|不乱猜|不亂猜|"
                        r"не знаю|нет (?:подтвержд|проверенн|данных|информац)|не буду гадать|неизвестн|no sé|no tengo|no voy a adivinar|desconoc|"
                        r"não sei|não tenho|não vou adivinhar|desconhec", re.I)


def unconfirmed_project_claim(q: str, text: str) -> bool:
    """A question about UniBlocks or ArenaSaw answered with a description nobody confirmed."""
    if not _UNDOCUMENTED.search(q or "") or not _UNDOCUMENTED.search(text or ""):
        return False
    return not _NOT_KNOWN.search(text or "")

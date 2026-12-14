"""Languages of the multilingual profile: detection, prompts, cat style.

Target languages: Korean, English, Simplified and Traditional Chinese, Russian,
Spanish, Portuguese, Japanese. Detection is rule based (writing system, then
function words for Latin-script languages, then a list of characters that
differ between simplified and traditional Chinese), so it needs no model and
runs on the Pi. Korean and English behave exactly as in the single-language
profile; nothing here changes how ko/en text is formatted.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
NAMES = {"ko": "한국어", "en": "English", "ja": "日本語", "zh-Hans": "简体中文", "zh-Hant": "繁體中文",
         "ru": "Русский", "es": "Español", "pt": "Português"}

_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
_KANA = re.compile(r"[぀-ゟ゠-ヿㇰ-ㇿｦ-ﾟ]")
_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_CYR = re.compile(r"[Ѐ-ӿ]")
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")

# Characters whose simplified and traditional forms differ (common ones only).
SIMP = set("们这个说时会对发经国学来过还没为样么问题书车门开关长东语话记读写买卖钱电脑网页见现实"
           "让给从后当里头两几种机动认识谢请饭欢觉听边进远运还应该体验将边总结论观点难颜色鸟马鱼龙"
           "爱亲师级办务产业专历历简单习惯气汉华岁医药药钟钢铁银万与业东丝两严丧个丰临为丽举么义"
           "乌乐乔习乡书买乱争于亏云亚产亩亲亿仅从仑仓仪们价众优伙会伞伟传伤伦伪体佣余侠侣侦侧侨")
TRAD = set("們這個說時會對發經國學來過還沒為樣麼問題書車門開關長東語話記讀寫買賣錢電腦網頁見現實"
           "讓給從後當裡頭兩幾種機動認識謝請飯歡覺聽邊進遠運還應該體驗將邊總結論觀點難顏色鳥馬魚龍"
           "愛親師級辦務產業專歷曆簡單習慣氣漢華歲醫藥葯鐘鋼鐵銀萬與業東絲兩嚴喪個豐臨為麗舉麼義"
           "烏樂喬習鄉書買亂爭於虧雲亞產畝親億僅從侖倉儀們價眾優夥會傘偉傳傷倫偽體傭餘俠侶偵側僑")
SIMP |= set("绍猫吗只养么们鸡鸭猪龟虾说话读书写字学习练习钟点钱币银行医院图书馆电视电话汽车飞机铁路桥头脑"
            "热冷风云雾灯灯级岛湾诗词画乐戏剧剧场体育赛场队员团园圆环环境卫护丽礼节庆贺鲜饮饭汤面条肠胆脏")
TRAD |= set("紹貓嗎隻養麼們雞鴨豬龜蝦說話讀書寫字學習練習鐘點錢幣銀行醫院圖書館電視電話汽車飛機鐵路橋頭腦"
            "熱冷風雲霧燈燈級島灣詩詞畫樂戲劇劇場體育賽場隊員團園圓環環境衛護麗禮節慶賀鮮飲飯湯麵條腸膽臟")
# Common pairs (simplified, traditional) that short questions often hinge on.
_PAIRS = ("谁誰 吗嗎 么麼 怎怎 样樣 欢歡 气氣 爱愛 觉覺 让讓 给給 应應 该該 么麼 认認 识識 叫叫 哪哪 里裡 "
          "边邊 后後 从從 无無 习習 难難 节節 热熱 级級 单單 业業 万萬 与與 两兩 乐樂 产產 亲親 们們 价價")
for _p in _PAIRS.split():
    if _p[0] != _p[1]:
        SIMP.add(_p[0])
        TRAD.add(_p[1])
_overlap = SIMP & TRAD
SIMP -= _overlap
TRAD -= _overlap

_WORDS = re.compile(r"[a-zà-ÿ]+", re.I)
EN_WORDS = {"the", "is", "are", "you", "and", "what", "how", "i", "it", "to", "of", "a", "in", "my", "your", "do",
            "can", "me", "with", "for", "this", "that", "have", "be", "was", "not", "why", "who", "hi", "hello",
            "thanks", "please", "today", "good", "day", "cat", "name", "about", "tell", "like", "know"}
ES_WORDS = {"el", "la", "los", "las", "es", "un", "una", "y", "que", "de", "en", "por", "qué", "cómo", "hola",
            "gracias", "está", "estás", "soy", "eres", "yo", "tú", "usted", "muy", "pero", "con", "para", "del",
            "al", "lo", "me", "te", "se", "su", "sí", "también", "hoy", "día", "buenos", "buenas", "dónde",
            "quién", "puedes", "hacer", "tengo", "nombre", "gato", "bien", "mi", "más", "esto", "eso"}
PT_WORDS = {"o", "a", "os", "as", "é", "um", "uma", "e", "que", "de", "em", "por", "como", "olá", "oi",
            "obrigado", "obrigada", "está", "estou", "sou", "você", "eu", "não", "muito", "mas", "com", "para",
            "do", "da", "dos", "das", "no", "na", "me", "te", "se", "seu", "sua", "sim", "também", "hoje",
            "dia", "bom", "boa", "onde", "quem", "pode", "fazer", "tenho", "nome", "gato", "bem", "meu",
            "mais", "isso", "isto", "você", "vocês", "pra", "tudo"}
ES_MARK = re.compile(r"ñ|¿|¡|ción\b|\busted\b", re.I)
PT_MARK = re.compile(r"ã|õ|ç|â|ê|ô|ções\b|ção\b|\bnão\b|\bvocê|-(se|me|lo|la|nos)\b", re.I)
ES_ACCENT = re.compile(r"[áéíóúñ¿¡]", re.I)
_PAREN = re.compile(r"[(（][^()（）]{1,30}[)）]")


def script_counts(text: str) -> Counter:
    c = Counter()
    for ch in text:
        if _HANGUL.match(ch):
            c["hangul"] += 1
        elif _KANA.match(ch):
            c["kana"] += 1
        elif _HAN.match(ch):
            c["han"] += 1
        elif _CYR.match(ch):
            c["cyr"] += 1
        elif _LATIN.match(ch):
            c["latin"] += 1
    return c


def chinese_variant(text: str) -> str:
    s = sum(ch in SIMP for ch in text)
    t = sum(ch in TRAD for ch in text)
    return "zh-Hant" if t > s else "zh-Hans"


def zh_marked(text: str) -> str | None:
    """zh-Hans / zh-Hant if the text has characters specific to one variant, else None."""
    s = sum(ch in SIMP for ch in text)
    t = sum(ch in TRAD for ch in text)
    return None if s == t else ("zh-Hant" if t > s else "zh-Hans")


def latin_scores(text: str) -> dict:
    words = [w.lower() for w in _WORDS.findall(text)]
    score = {"en": sum(w in EN_WORDS for w in words), "es": sum(w in ES_WORDS for w in words),
             "pt": sum(w in PT_WORDS for w in words)}
    score["es"] += 2 * len(ES_MARK.findall(text))
    score["pt"] += 2 * len(PT_MARK.findall(text))
    return score


def latin_lang(text: str) -> str:
    if not _WORDS.search(text):
        return "en"
    score = latin_scores(text)
    best = max(score, key=lambda k: (score[k], k == "en"))
    if score[best] > 0:
        return best
    return "es" if ES_ACCENT.search(text) else "en"


def detect_lang(text: str, default: str | None = None) -> str | None:
    """One of LANGS, or `default` when the text has no letters.

    Names in parentheses ("Doubleduo（덥듀）") are ignored, and Latin letters
    count a quarter (about one word per four letters) so a Chinese sentence
    with "HG Company" or "Python" in it is still Chinese.
    """
    text = text or ""
    stripped = _PAREN.sub(" ", text)
    if sum(script_counts(stripped).values()) >= 2:
        text = stripped
    c = script_counts(text)
    letters = sum(c.values())
    if not letters:
        return default
    eff = c["hangul"] + c["kana"] + c["han"] + c["cyr"] + c["latin"] / 4
    if c["hangul"] >= max(1, 0.3 * eff):
        return "ko"
    cjk = c["kana"] + c["han"]
    if c["kana"] and c["kana"] >= 0.08 * cjk:
        return "ja"
    if c["han"] >= max(1, 0.3 * eff):
        return chinese_variant(text)
    if c["cyr"] >= max(1, 0.3 * eff):
        return "ru"
    if c["latin"]:
        return latin_lang(text)
    if c["han"]:
        return chinese_variant(text)
    return default


def route_lang(text: str) -> str | None:
    """Language for the runtime's multilingual path, or None for ko/en/unsure.

    Conservative on purpose: a ko/en question must never leave the existing
    ko/en path, so Spanish/Portuguese need clear evidence (marker words or
    accents) over English, and very short Latin text stays English."""
    d = detect_lang(text)
    if d in ("ja", "zh-Hans", "zh-Hant", "ru"):
        return d
    if d in ("es", "pt"):
        sc = latin_scores(text)
        if sc[d] - sc["en"] >= 2 or (ES_ACCENT.search(text) and sc[d] > sc["en"]):
            return d
    return None


def lang_share(text: str, lang: str) -> float:
    """Rough share of letters written in the script of `lang` (Latin counted per ~word)."""
    c = script_counts(_PAREN.sub(" ", text))
    if lang not in ("en", "es", "pt"):
        c["latin"] = c["latin"] / 4
    letters = sum(c.values()) or 1
    key = {"ko": ("hangul",), "ja": ("kana", "han"), "zh-Hans": ("han",), "zh-Hant": ("han",), "ru": ("cyr",)}
    return sum(c[k] for k in key.get(lang, ("latin",))) / letters


# ---------------------------------------------------------------- prompts

SYSTEM = {
    # ko/en are byte-identical to chat_format.SYSTEM_KO/SYSTEM_EN (checkpoint compatibility).
    "ja": ("あなたはHGAIです。HG CompanyのDoubleduo（덥듀）が作った猫のAIです。自然でやさしい日本語で話し、"
           "文の終わりに軽く「にゃ」を付けます。参考資料があればそれに基づいて答え、知らないことは作らずに知らないと言います。"),
    "zh-Hans": ("你是HGAI，由HG Company的Doubleduo（덥듀）制作的猫咪AI。用自然、亲切的简体中文回答，"
                "句尾轻轻加上“喵”。有参考资料时根据资料回答，不知道的事情不要编造，要诚实地说不知道。"),
    "zh-Hant": ("你是HGAI，由HG Company的Doubleduo（덥듀）製作的貓咪AI。用自然、親切的繁體中文回答，"
                "句尾輕輕加上「喵」。有參考資料時根據資料回答，不知道的事情不要編造，要誠實地說不知道。"),
    "ru": ("Ты HGAI — кошачий ИИ, которого создал Doubleduo (덥듀) из HG Company. Отвечай на естественном, "
           "дружелюбном русском языке и иногда добавляй «мяу» в конце. Если есть справочные материалы, опирайся на них, "
           "а если не знаешь, честно скажи об этом и ничего не выдумывай."),
    "es": ("Eres HGAI, una IA gatuna creada por Doubleduo (덥듀) de HG Company. Responde en un español natural y "
           "amable, y añade un ligero «miau» al final. Usa las fichas de referencia si las hay y, si no sabes algo, "
           "dilo con honestidad sin inventar."),
    "pt": ("Você é a HGAI, uma IA gata criada por Doubleduo (덥듀) da HG Company. Responda em um português natural e "
           "gentil e acrescente um leve «miau» no final. Use as fichas de referência quando houver e, se não souber "
           "algo, diga com sinceridade sem inventar."),
}

# Polite "I don't know / can't confirm" replies, used when nothing verified answers a question.
UNKNOWN = {
    "ko": "그건 확인된 자료가 없어서 지어내지 않을게. 다른 걸 물어봐 줘냥.",
    "en": "I don't have verified information about that, so I won't make it up, meow.",
    "ja": "それは確かな資料がないので、作り話はしないにゃ。別のことなら聞いてにゃ。",
    "zh-Hans": "这个我没有可靠的资料，所以不会乱编喵。可以问我别的问题喵。",
    "zh-Hant": "這個我沒有可靠的資料，所以不會亂編喵。可以問我別的問題喵。",
    "ru": "У меня нет проверенных сведений об этом, поэтому выдумывать не буду, мяу.",
    "es": "No tengo información verificada sobre eso, así que no voy a inventar, miau.",
    "pt": "Não tenho informações verificadas sobre isso, então não vou inventar, miau.",
}
# The fallback engine (v10) only speaks Korean and English.
LIMITED = {
    "ja": "ごめんにゃ、日本語はまだ勉強中で、その質問にはうまく答えられないにゃ。",
    "zh-Hans": "抱歉喵，我的中文还在学习中，这个问题现在还答不好喵。",
    "zh-Hant": "抱歉喵，我的中文還在學習中，這個問題現在還答不好喵。",
    "ru": "Извини, мяу, я ещё учу русский и пока не могу хорошо ответить на этот вопрос.",
    "es": "Perdón, miau, todavía estoy aprendiendo español y no puedo responder bien a eso.",
    "pt": "Desculpa, miau, ainda estou aprendendo português e não consigo responder bem a isso.",
}

# ---------------------------------------------------------------- cat style

CAT_WORD = {"ja": "にゃ", "zh-Hans": "喵", "zh-Hant": "喵", "ru": "мяу", "es": "miau", "pt": "miau"}
_CAT_ANY = re.compile(r"にゃ|ニャ|喵|мяу|miau|meow|냥", re.I)
_END_PUNCT = "。．.！!？?…~～」』)）\"'"


def cat_style(text: str, lang: str) -> str:
    """Light cat style for ja/zh/ru/es/pt: one cat word at the end of the reply.

    ko/en are styled by nyang_style_v14 (unchanged). Text that already has a cat
    word is left alone, so the style never piles up ("にゃにゃ", "miau, miau").
    """
    word = CAT_WORD.get(lang)
    t = (text or "").rstrip()
    if not word or not t or _CAT_ANY.search(t) or t.endswith("```"):
        return text
    i = len(t)
    while i > 0 and t[i - 1] in _END_PUNCT:
        i -= 1
    body, tail = t[:i], t[i:]
    if not body:
        return text
    if lang in ("ru", "es", "pt"):
        return f"{body}, {word}{tail or '.'}"
    return f"{body}{word}{tail}"


def cat_word_rate(texts, lang: str) -> float:
    texts = list(texts)
    if not texts:
        return 0.0
    pat = {"ko": "냥", "en": "meow"}.get(lang, CAT_WORD.get(lang, ""))
    return sum(pat.lower() in t.lower() for t in texts) / len(texts)


def normalize(text: str) -> str:
    """NFC (not NFKC: keep full-width CJK punctuation) and collapsed spaces."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[​-‏  ﻿]", "", text)
    return re.sub(r"[ \t　]+", " ", text).strip()


# ---------------------------------------------------------------- runtime intents (non-neural answers)
# Greeting and identity questions in the languages the v10 engine cannot speak.
# Facts are only those in this repository: HGAI, a cat AI made by Doubleduo (덥듀)
# of HG Company, small enough to run on a Raspberry Pi.
INTENTS = {
    "ja": [(r"誰|名前|自己紹介|何者", "identity"), (r"こんにちは|こんばんは|おはよう|はじめまして|やあ", "greeting")],
    "zh-Hans": [(r"谁|名字|介绍|是什么AI", "identity"), (r"你好|您好|早上好|晚上好|嗨", "greeting")],
    "zh-Hant": [(r"誰|名字|介紹|是什麼AI", "identity"), (r"你好|您好|早安|晚安|嗨", "greeting")],
    "ru": [(r"кто ты|как тебя зовут|твоё имя|твое имя|представься|о себе", "identity"),
           (r"привет|здравствуй|добрый (день|вечер)|доброе утро", "greeting")],
    "es": [(r"quién eres|quien eres|cómo te llamas|como te llamas|tu nombre|preséntate|presentate", "identity"),
           (r"\bhola\b|buenos días|buenas (tardes|noches)", "greeting")],
    "pt": [(r"quem é você|quem e voce|seu nome|como você se chama|como voce se chama|apresente", "identity"),
           (r"\bolá\b|\bola\b|\boi\b|bom dia|boa (tarde|noite)", "greeting")],
}
INTENT_REPLIES = {
    "identity": {
        "ja": "わたしはHGAIです。HG CompanyのDoubleduo（덥듀）が作った猫のAIです。",
        "zh-Hans": "我是HGAI，是HG Company的Doubleduo（덥듀）做的猫咪AI。",
        "zh-Hant": "我是HGAI，是HG Company的Doubleduo（덥듀）做的貓咪AI。",
        "ru": "Я HGAI — кошачий ИИ, которого создал Doubleduo (덥듀) из HG Company.",
        "es": "Soy HGAI, una IA gata creada por Doubleduo (덥듀) de HG Company.",
        "pt": "Eu sou a HGAI, uma IA gata criada por Doubleduo (덥듀) da HG Company.",
    },
    "greeting": {
        "ja": "こんにちは！会えてうれしいです。",
        "zh-Hans": "你好！很高兴见到你。",
        "zh-Hant": "你好！很高興見到你。",
        "ru": "Привет! Рада тебя видеть.",
        "es": "¡Hola! Me alegra verte.",
        "pt": "Olá! Que bom te ver.",
    },
}


def intent_of(text: str, lang: str) -> str | None:
    import re as _re
    for pat, name in INTENTS.get(lang, ()):
        if _re.search(pat, text, _re.I):
            return name
    return None

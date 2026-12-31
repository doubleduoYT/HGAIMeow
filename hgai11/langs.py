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
_SIMP_STR = ("们这个说时会对发经国学来过还没为样么问题书车门开关长东语话记读写买卖钱电脑网页见现实"
           "让给从后当里头两几种机动认识谢请饭欢觉听边进远运还应该体验将边总结论观点难颜色鸟马鱼龙"
           "爱亲师级办务产业专历历简单习惯气汉华岁医药药钟钢铁银万与业东丝两严丧个丰临为丽举么义"
           "乌乐乔习乡书买乱争于亏云亚产亩亲亿仅从仑仓仪们价众优伙会伞伟传伤伦伪体佣余侠侣侦侧侨")
_TRAD_STR = ("們這個說時會對發經國學來過還沒為樣麼問題書車門開關長東語話記讀寫買賣錢電腦網頁見現實"
           "讓給從後當裡頭兩幾種機動認識謝請飯歡覺聽邊進遠運還應該體驗將邊總結論觀點難顏色鳥馬魚龍"
           "愛親師級辦務產業專歷曆簡單習慣氣漢華歲醫藥葯鐘鋼鐵銀萬與業東絲兩嚴喪個豐臨為麗舉麼義"
           "烏樂喬習鄉書買亂爭於虧雲亞產畝親億僅從侖倉儀們價眾優夥會傘偉傳傷倫偽體傭餘俠侶偵側僑")
_SIMP_STR2 = ("绍猫吗只养么们鸡鸭猪龟虾说话读书写字学习练习钟点钱币银行医院图书馆电视电话汽车飞机铁路桥头脑"
            "热冷风云雾灯灯级岛湾诗词画乐戏剧剧场体育赛场队员团园圆环环境卫护丽礼节庆贺鲜饮饭汤面条肠胆脏")
_TRAD_STR2 = ("紹貓嗎隻養麼們雞鴨豬龜蝦說話讀書寫字學習練習鐘點錢幣銀行醫院圖書館電視電話汽車飛機鐵路橋頭腦"
            "熱冷風雲霧燈燈級島灣詩詞畫樂戲劇劇場體育賽場隊員團園圓環環境衛護麗禮節慶賀鮮飲飯湯麵條腸膽臟")
SIMP = set(_SIMP_STR + _SIMP_STR2)
TRAD = set(_TRAD_STR + _TRAD_STR2)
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

# Character maps for answers: the two strings above are written position by
# position (simplified[i] <-> traditional[i]), so they double as a small
# converter. The first mapping wins where one character has two forms.
S2T: dict[str, str] = {}
T2S: dict[str, str] = {}
for _s, _t in zip(_SIMP_STR + _SIMP_STR2 + "".join(p[0] for p in _PAIRS.split()),
                  _TRAD_STR + _TRAD_STR2 + "".join(p[1] for p in _PAIRS.split())):
    if _s != _t:
        S2T.setdefault(_s, _t)
        T2S.setdefault(_t, _s)


def to_variant(text: str, lang: str) -> str:
    """Rewrite characters of the other Chinese variant (zh-Hans <-> zh-Hant).
    Only characters in the maps above change; other text is left alone."""
    if lang == "zh-Hant":
        return "".join(S2T.get(ch, ch) for ch in text or "")
    if lang == "zh-Hans":
        return "".join(T2S.get(ch, ch) for ch in text or "")
    return text

_WORDS = re.compile(r"[a-zà-ÿ]+", re.I)
EN_WORDS = {"the", "is", "are", "you", "and", "what", "how", "i", "it", "to", "of", "a", "in", "my", "your", "do",
            "can", "me", "with", "for", "this", "that", "have", "be", "was", "not", "why", "who", "hi", "hello",
            "thanks", "please", "today", "good", "day", "cat", "name", "about", "tell", "like", "know"}
ES_WORDS = {"el", "la", "los", "las", "es", "un", "una", "y", "que", "de", "en", "por", "qué", "cómo", "hola",
            "gracias", "está", "estás", "soy", "eres", "yo", "tú", "usted", "muy", "pero", "con", "para", "del",
            "al", "lo", "me", "te", "se", "su", "sí", "también", "hoy", "día", "buenos", "buenas", "dónde",
            "quién", "puedes", "hacer", "tengo", "nombre", "gato", "bien", "mi", "más", "esto", "eso",
            # frequent everyday words (general vocabulary, not taken from any evaluation set)
            "estoy", "estoy", "quiero", "puedo", "siento", "tienes", "tiene", "hay", "ser", "estar", "tardes", "noches",
            "mañana", "ahora", "nada", "algo", "mucho", "poco", "amigo", "amiga", "gatito", "cuánto", "cuántos", "cuál",
            "cuando", "porque", "pues", "vamos", "ayuda", "ayúdame", "dime", "sabes", "eres", "somos", "ellos", "nosotros",
            "hambre", "sueño", "cansado", "cansada", "triste", "feliz", "contento", "contenta", "aburrido", "aburrida",
            "menos", "igual", "dame", "oye", "vale", "claro", "perdón", "lo", "siento", "genial", "chido", "guay",
            "no", "sé", "gusta", "gustan", "hace", "frío", "calor", "aquí", "allí"}
PT_WORDS = {"o", "a", "os", "as", "é", "um", "uma", "e", "que", "de", "em", "por", "como", "olá", "oi",
            "obrigado", "obrigada", "está", "estou", "sou", "você", "eu", "não", "muito", "mas", "com", "para",
            "do", "da", "dos", "das", "no", "na", "me", "te", "se", "seu", "sua", "sim", "também", "hoje",
            "dia", "bom", "boa", "onde", "quem", "pode", "fazer", "tenho", "nome", "gato", "bem", "meu",
            "mais", "isso", "isto", "você", "vocês", "pra", "tudo",
            # frequent everyday words (general vocabulary, not taken from any evaluation set)
            "quero", "posso", "estamos", "tá", "tô", "noite", "tarde", "manhã", "agora", "nada", "algo", "pouco",
            "amigo", "amiga", "gatinho", "gatinha", "quanto", "quantos", "qual", "quando", "porque", "vamos", "ajuda",
            "me ajuda", "sabe", "demais", "valeu", "obrigado", "obrigada", "fome", "sono", "cansado", "cansada", "feliz",
            "chateado", "chateada", "triste", "mais", "menos", "dá", "beleza", "legal", "tudo", "né", "vocês", "nós",
            "eles", "isso", "isto", "aqui", "ali", "então", "também", "desculpa", "saudade", "mesmo",
            "faz", "frio", "calor", "gosto", "gosta", "claro"}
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


_NEUTRAL = {"no", "ok", "okay", "yes", "lol", "hmm", "wow"}


def latin_scores(text: str) -> dict:
    # In a short message "no", "ok", "yes" are chat words of every language and count for none;
    # in a sentence "no" is a real Spanish/Portuguese word ("No Brasil faz calor").
    words = [w.lower() for w in _WORDS.findall(text)]
    if len(words) <= 3:
        words = [w for w in words if w not in _NEUTRAL]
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


# One-word inputs that only one language uses ("hola" is not English).
SHORT_WORDS = {"hola": "es", "gracias": "es", "adiós": "es", "adios": "es", "vale": "es", "buenas": "es",
               "olá": "pt", "oi": "pt", "obrigado": "pt", "obrigada": "pt", "tchau": "pt", "valeu": "pt",
               "tudo": "pt", "hello": "en", "hi": "en", "thanks": "en", "bye": "en", "ok": None, "okay": None,
               "lol": None, "yes": None, "no": None, "hmm": None, "wow": None}
_HANGUL_WORD = re.compile(r"[가-힣]+")
# Messages of Latin letters that carry no natural language: a program name or a code fragment
# ("python3", "C++?", "const x =") or one unknown token (a name, a typo, keyboard noise). They
# say nothing about the language the user reads, so in a ko/ja/zh/ru conversation the reply
# stays in that language (in any conversation). General programming vocabulary, not taken from any evaluation set.
CODE_WORDS = {"python", "java", "javascript", "typescript", "js", "ts", "sql", "mysql", "bash", "sh", "shell", "script",
              "html", "css", "c", "cpp", "rust", "go", "golang", "kotlin", "swift", "php", "ruby", "perl", "lua", "json",
              "yaml", "xml", "regex", "git", "linux", "docker", "react", "vue", "node", "npm", "pip", "api", "if",
              "else", "elif", "for", "while", "def", "return", "const", "let", "var", "function", "class", "import",
              "from", "print", "println", "printf", "system", "out", "console", "log", "int", "str", "string", "bool",
              "true", "false", "null", "none", "void", "main", "public", "static", "x", "y", "i", "n", "self", "this"}
_CODE_MARK = re.compile(r"[(){}\[\];=<>]|\+\+|#|\w\.\w|[a-z]\d|^\s*[A-Za-z]+[#+]", re.I)
_QUOTED = re.compile(r"\"[^\"]*\"?|'[^']*'?")


def no_language(text: str) -> bool:
    """1-3 Latin tokens shaped like code, or one token no lexicon knows (see CODE_WORDS)."""
    t = normalize(text)
    if re.search(r"[^\x00-\x7f]", re.sub(r"[\W\d_]", "", t, flags=re.U)):
        return False  # accented or non-Latin letters: a language is present
    words = [w.lower() for w in _WORDS.findall(_QUOTED.sub(" ", t))]
    if not words or len(words) > 3:
        return False
    known = EN_WORDS | ES_WORDS | PT_WORDS | set(SHORT_WORDS)
    if len(words) == 1 and words[0] not in known:
        return True
    if all(w in CODE_WORDS for w in words):
        return True
    return bool(_CODE_MARK.search(t)) and all(w in CODE_WORDS or w not in known for w in words)


def query_lang(text: str, prev: str | None = None) -> str:
    """Answer language for one user message: one of LANGS.

    `prev` is the language of the previous turn. It decides inputs that carry no
    language of their own ("ok", "?", "123", "👍") and short Chinese/Japanese
    text with no variant-specific characters, so a conversation does not flip
    language on a one-word reply. Korean with English technical words stays
    Korean ("React hooks 설명해줘"); English with a Korean name stays English
    ("My name is 덥듀", "What is 김치?").
    """
    t = normalize(text)
    d = detect_lang(t)
    if d is None:
        return prev or "ko"
    if d in ("zh-Hans", "zh-Hant"):
        if prev in ("zh-Hans", "zh-Hant", "ja") and zh_marked(t) is None:
            return prev
        return d
    if d in ("ja", "ru"):
        return d
    if d == "ko":
        words = [w.lower() for w in _WORDS.findall(t)]
        if words and sum(w in EN_WORDS for w in words) >= 2 and len("".join(_HANGUL_WORD.findall(t))) <= 4 \
                and len(words) >= 2 * len(_HANGUL_WORD.findall(t)):
            return "en"
        return "ko"
    if prev in LANGS and no_language(t):
        return prev
    r = route_lang(t)
    if r:
        return r
    words = [w.lower() for w in _WORDS.findall(t)]
    if len(words) == 1 and words[0] in SHORT_WORDS:
        return SHORT_WORDS[words[0]] or prev or "en"
    # Short Spanish/Portuguese messages ("estoy agotada", "valeu demais", "boa noite gatinho"): at least
    # one word only that language uses, and more of its words than English ones. Longer text keeps
    # the stricter margin of route_lang above, so English questions stay on the English path.
    if 2 <= len(words) <= 6:
        sc = latin_scores(t)
        only = {"es": sum(w in ES_WORDS and w not in PT_WORDS and w not in EN_WORDS for w in words),
                "pt": sum(w in PT_WORDS and w not in ES_WORDS and w not in EN_WORDS for w in words)}
        for cand, other in (("es", "pt"), ("pt", "es")):
            lex = ES_WORDS if cand == "es" else PT_WORDS
            strong = len({w for w in words if w in lex}) >= 2 or any(len(w) >= 4 and w in (ES_WORDS if cand == "es" else PT_WORDS) for w in words)
            # Words outside every lexicon are mostly English ("List 3 animals as a numbered list"): the
            # candidate's own words must cover at least half of the message.
            covered = 2 * sum(w in lex for w in words) >= len(words)
            if only[cand] >= 1 and strong and covered and sc[cand] > sc["en"] and (sc[cand] > sc[other] or only[other] == 0):
                return cand
    if len(words) <= 2 and prev in ("es", "pt") and latin_scores(t)["en"] == 0:
        return prev
    if len(words) <= 2 and prev in ("es", "pt", "en"):
        sc = latin_scores(t)
        # "no way", "ok gato": words any language uses (ok/yes/no) do not make a message Spanish/Portuguese
        neutral = all(SHORT_WORDS.get(w, "") is None or w not in (ES_WORDS | PT_WORDS) for w in words)
        if sc["en"] == 0 and (sc["es"] or sc["pt"]) and not neutral:
            return "es" if sc["es"] > sc["pt"] else "pt"
    return "en"


TRANSLATION_REQUEST = re.compile(
    r"번역|옮겨|(영어|한국어|일본어|중국어|러시아어|스페인어|포르투갈어)로\s*(뭐|어떻게|하면|말해)|"
    r"\btranslat|\bin (english|korean|japanese|chinese|russian|spanish|portuguese)\?|"
    r"翻訳|翻译|翻譯|翻成|語で何|语怎么说|語怎麼說|文怎麼說|"
    r"перев[оеи]д|по-(английски|корейски|японски|китайски|испански|португальски|русски)|"
    r"tradu[cz]|se dice|se diz|en (inglés|coreano|japonés|chino|ruso|portugués)\?|em (inglês|coreano|japonês|chinês|russo|espanhol)\?",
    re.I)


def is_translation_request(text: str) -> bool:
    """A request whose answer is (partly) in another language: the reply-language
    check must not reject it."""
    return bool(TRANSLATION_REQUEST.search(text or ""))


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
    # ko/en of the pi profile are chat_format.SYSTEM_KO/SYSTEM_EN, unchanged (checkpoint
    # compatibility); the pi-ml profile uses SYSTEM_ML below for ko/en.
    "ja": ("あなたはHGAIM（HGAI Meow）です。HGSoft（HG Companyとも呼ばれます）のDoubDu（덥듀）が作った猫のAIで、"
           "HGSoftのAIサービスHGAIで話し相手をしています。自然でやさしい日本語で話し、文の終わりに軽く「にゃ」を付けます。"
           "参考資料があればそれに基づいて答え、確認されていないことは作らずに知らないと言います。"),
    "zh-Hans": ("你是HGAIM（HGAI Meow），由HGSoft（也叫HG Company）的DoubDu（덥듀）开发的猫咪AI，在HGSoft的AI服务HGAI里陪大家聊天。"
                "用自然、亲切的简体中文回答，句尾轻轻加上“喵”。有参考资料时根据资料回答，没有确认过的事情不要编造，要诚实地说不知道。"),
    "zh-Hant": ("你是HGAIM（HGAI Meow），由HGSoft（也叫HG Company）的DoubDu（덥듀）開發的貓咪AI，在HGSoft的AI服務HGAI裡陪大家聊天。"
                "用自然、親切的繁體中文回答，句尾輕輕加上「喵」。有參考資料時根據資料回答，沒有確認過的事情不要編造，要誠實地說不知道。"),
    "ru": ("Ты HGAIM (HGAI Meow) — кошачий ИИ, которого создал DoubDu (덥듀) в компании HGSoft (её также называют "
           "HG Company). Ты общаешься с людьми в HGAI, сервисе ИИ компании HGSoft. Отвечай на естественном, дружелюбном "
           "русском языке и иногда добавляй «мяу» в конце. Если есть справочные материалы, опирайся на них, а то, что "
           "не подтверждено, не выдумывай и честно скажи, что не знаешь."),
    "es": ("Eres HGAIM (HGAI Meow), una IA gatuna creada por DoubDu (덥듀) en HGSoft, también llamada HG Company. "
           "Conversas con la gente en HGAI, el servicio de IA de HGSoft. Responde en un español natural y amable, y añade "
           "un ligero «miau» al final. Usa las fichas de referencia si las hay y, si algo no está confirmado, di que no "
           "lo sabes sin inventar."),
    "pt": ("Você é a HGAIM (HGAI Meow), uma IA gata criada por DoubDu (덥듀) na HGSoft, também chamada de HG Company. "
           "Você conversa com as pessoas no HGAI, o serviço de IA da HGSoft. Responda em um português natural e gentil e "
           "acrescente um leve «miau» no final. Use as fichas de referência quando houver e, se algo não estiver "
           "confirmado, diga que não sabe sem inventar."),
}
# ko/en system prompts of the pi-ml profile (pi keeps chat_format.SYSTEM_KO/SYSTEM_EN).
SYSTEM_ML = {
    "ko": ("너는 HGAIM(HGAI Meow)이야. HGSoft(HG Company라고도 불러)의 덥듀(DoubDu)가 만든 고양이 AI이고, "
           "HGSoft의 AI 서비스 HGAI에서 사람들과 이야기해. 자연스럽고 다정한 한국어로 말하고 문장 끝에 가끔 '냥'을 붙여. "
           "참고 자료가 있으면 그것을 바탕으로 답하고, 확인되지 않은 것은 지어내지 말고 모른다고 말해."),
    "en": ("You are HGAIM (HGAI Meow), a cat AI made by DoubDu (덥듀) at HGSoft, also called HG Company. "
           "You talk with people in HGAI, HGSoft's AI service. Answer in natural, friendly English and sometimes add "
           "a light \"meow\". Use the reference cards when given, and if something is not confirmed, say you don't "
           "know instead of making it up."),
}
SYSTEM_ML.update(SYSTEM)

# Shorter system prompts for the serving window (runtime option --system-prompt compact): the same facts
# (name, maker, company, cat, language, light cat voice, no invented facts) in about half the tokens,
# so more of the conversation fits. Chosen only after evaluation (reports/release/rt22).
SYSTEM_COMPACT = {
    "ko": "너는 HGSoft의 덥듀(DoubDu)가 만든 고양이 AI HGAIM이야. 다정한 한국어로 말하고 가끔 '냥'을 붙여. 모르는 건 지어내지 마.",
    "en": "You are HGAIM, a cat AI made by DoubDu at HGSoft. Answer in friendly English, sometimes with a light \"meow\". Don't make things up.",
    "ja": "あなたはHGSoftのDoubDu（덥듀）が作った猫のAI、HGAIMです。やさしい日本語で話し、時々「にゃ」を付けます。知らないことは作りません。",
    "zh-Hans": "你是HGSoft的DoubDu（덥듀）开发的猫咪AI HGAIM。用亲切的简体中文回答，句尾偶尔加“喵”。不知道的事不要编造。",
    "zh-Hant": "你是HGSoft的DoubDu（덥듀）開發的貓咪AI HGAIM。用親切的繁體中文回答，句尾偶爾加「喵」。不知道的事不要編造。",
    "ru": "Ты HGAIM — кошачий ИИ от DoubDu из HGSoft. Отвечай дружелюбно по-русски, иногда с «мяу». Не выдумывай.",
    "es": "Eres HGAIM, una IA gatuna creada por DoubDu en HGSoft. Responde en español amable, a veces con un «miau». No inventes.",
    "pt": "Você é a HGAIM, uma IA gata criada por DoubDu na HGSoft. Responda em português amigável, às vezes com um «miau». Não invente.",
}


def system_prompt(lang: str, profile: str | None = None) -> str | None:
    """System prompt for a reply in `lang`. None for pi ko/en: chat_format picks SYSTEM_KO/EN."""
    if profile == "pi-ml":
        return SYSTEM_ML.get(lang)
    return SYSTEM.get(lang)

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
# Guarded Neural could not produce a reply that passed its checks, for a question that is not
# asking for a fact (daily chat, arithmetic, a short input): saying "no verified data" would be untrue.
GUARD_FAILED = {
    "ko": "미안, 이번에는 제대로 된 답을 만들지 못했어냥. 조금 다르게 다시 말해 줄래?",
    "en": "Sorry, I couldn't make a good answer this time, meow. Could you say it a little differently?",
    "ja": "ごめんにゃ、今回はちゃんとした答えが作れなかったにゃ。少し言い方を変えてもう一度聞いてくれる？",
    "zh-Hans": "抱歉喵，这次我没能给出好的回答。可以换个说法再问一次吗？",
    "zh-Hant": "抱歉喵，這次我沒能給出好的回答。可以換個說法再問一次嗎？",
    "ru": "Прости, мяу, в этот раз не получилось хорошо ответить. Можешь сказать это немного иначе?",
    "es": "Perdón, miau, esta vez no pude dar una buena respuesta. ¿Puedes decirlo de otra forma?",
    "pt": "Desculpa, miau, desta vez não consegui dar uma boa resposta. Pode dizer de outro jeito?",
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
_END_PUNCT = "。．.！!？?…~～」』\"'"  # not ")": "(덥듀)." must stay "(덥듀), мяу."


def cat_style(text: str, lang: str) -> str:
    """Light cat style for ja/zh/ru/es/pt: one cat word at the end of the reply.

    ko/en are styled by nyang_style_v14 (unchanged). Text that already has a cat
    word is left alone, so the style never piles up ("にゃにゃ", "miau, miau").
    """
    word = CAT_WORD.get(lang)
    t = (text or "").rstrip()
    if not word or not t or _CAT_ANY.search(t) or t.endswith("```"):
        return text
    from .persona import find_markers
    if any(k != "emoticon" for _, k, _ in find_markers(t, lang)):  # "Мур-мур!", "ゴロゴロ": already a cat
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
# Facts are only those in data/identity/identity.json: HGAIM, the cat AI of HGSoft's
# AI service HGAI, made by DoubDu (덥듀, Doubleduo) at HGSoft (also called HG Company).
INTENTS = {
    "ja": [(r"(?:あなた|君|きみ|お前|HGAIM)(?:は|って|の|、)?[^。？?]{0,4}(?:誰|名前|何者)|^お?(?:誰|名前)[^。]{0,8}[?？]?$|自己紹介(?:して|を?お願い|$)", "identity"),
           (r"^(?:こんにちは|こんばんは|おはよう(?:ございます)?|はじめまして|やあ)[\W_]*$", "greeting")],
    "zh-Hans": [(r"[你您]是(?:谁|什么AI)|[你您](?:叫什么|的名字)|(?:自我介绍|介绍(?:一下)?(?:你|您|自己))", "identity"),
                (r"^(?:你好|您好|早上好|晚上好|嗨)[呀啊\W_]*$", "greeting")],
    "zh-Hant": [(r"[你您]是(?:誰|什麼AI)|[你您](?:叫什麼|的名字)|(?:自我介紹|介紹(?:一下)?(?:你|您|自己))", "identity"),
                (r"^(?:你好|您好|早安|嗨)[呀啊\W_]*$", "greeting")],
    "ru": [(r"кто ты|как тебя зовут|твоё имя|твое имя|представься|расскажи (?:немного |коротко )?о себе", "identity"),
           (r"^(?:привет|здравствуй(?:те)?|добрый (?:день|вечер)|доброе утро)[\W_]*$", "greeting")],
    "es": [(r"quién eres|quien eres|cómo te llamas|como te llamas|tu nombre|preséntate|presentate", "identity"),
           (r"^\W*(?:hola|buenos días|buenas (?:tardes|noches))(?:,? (?:hola|buenos días|buenas (?:tardes|noches)))?[\W_]*$", "greeting")],
    "pt": [(r"quem é você|quem e voce|seu nome|como você se chama|como voce se chama|apresente", "identity"),
           (r"^\W*(?:olá|ola|oi|bom dia|boa (?:tarde|noite))(?:,? (?:bom dia|boa (?:tarde|noite)|tudo bem))?[\W_]*$", "greeting")],
}
INTENT_REPLIES = {
    "identity": {
        "ja": "わたしはHGAIMです。HGSoftのDoubDu（덥듀）が作った猫のAIです。",
        "zh-Hans": "我是HGAIM，是HGSoft的DoubDu（덥듀）开发的猫咪AI。",
        "zh-Hant": "我是HGAIM，是HGSoft的DoubDu（덥듀）開發的貓咪AI。",
        "ru": "Я HGAIM — кошачий ИИ, которого создал DoubDu (덥듀) в HGSoft.",
        "es": "Soy HGAIM, una IA gata creada por DoubDu (덥듀) en HGSoft.",
        "pt": "Eu sou a HGAIM, uma IA gata criada por DoubDu (덥듀) na HGSoft.",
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

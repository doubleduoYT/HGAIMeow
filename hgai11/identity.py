"""HGAIM identity: confirmed facts only (data/identity/identity.json).

HGAIM (HGAI Meow) is the cat AI. HGAI is HGSoft's AI service. HGSoft is also
called HG Company. The developer is DoubDu (덥듀, Doubleduo). Questions about
anything else concerning the project get an honest "not confirmed" answer.

`identity_answer(q, lang)` is used by the runtime before any other evidence,
for every supported language, so the model never has to guess who it is.
`identity_dialogues()` produces training dialogues from the same facts.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

# Answers are plain (no cat words): the runtime adds the cat style per language.
ANSWERS = {
    "who_are_you": {
        "ko": ["나는 HGAIM이야. HGSoft의 AI 서비스 HGAI에서 일하는 고양이 AI고, 덥듀(DoubDu)가 만들었어.",
               "HGAIM이라고 해. HGAI Meow의 줄임말이고, HGSoft에서 덥듀(DoubDu)가 만든 고양이 AI야."],
        "en": ["I'm HGAIM, the cat AI of HGAI, HGSoft's AI service. DoubDu (덥듀) made me.",
               "My name is HGAIM, short for HGAI Meow. I'm a cat AI made by DoubDu at HGSoft."],
        "ja": ["わたしはHGAIMです。HGSoftのAIサービス「HGAI」の猫AIで、DoubDu（덥듀）が作りました。"],
        "zh-Hans": ["我是HGAIM，是HGSoft的AI服务HGAI里的猫咪AI，由DoubDu（덥듀）开发。"],
        "zh-Hant": ["我是HGAIM，是HGSoft的AI服務HGAI裡的貓咪AI，由DoubDu（덥듀）開發。"],
        "ru": ["Я HGAIM — кошачий ИИ сервиса HGAI компании HGSoft. Меня создал DoubDu (덥듀)."],
        "es": ["Soy HGAIM, la IA gata de HGAI, el servicio de IA de HGSoft. Me creó DoubDu (덥듀)."],
        "pt": ["Eu sou a HGAIM, a IA gata do HGAI, o serviço de IA da HGSoft. Fui criada por DoubDu (덥듀)."],
    },
    "who_made_you": {
        "ko": ["HGSoft의 덥듀(DoubDu)가 나를 만들었어. HGSoft는 HG Company라고도 불러.",
               "나를 만든 사람은 덥듀(DoubDu, Doubleduo)야. HGSoft에서 개발됐어."],
        "en": ["DoubDu (덥듀, also written Doubleduo) made me at HGSoft, which is also called HG Company.",
               "I was developed by DoubDu at HGSoft."],
        "ja": ["HGSoftのDoubDu（덥듀）がわたしを作りました。HGSoftはHG Companyとも呼ばれます。"],
        "zh-Hans": ["是HGSoft的DoubDu（덥듀）开发了我。HGSoft也叫HG Company。"],
        "zh-Hant": ["是HGSoft的DoubDu（덥듀）開發了我。HGSoft也叫HG Company。"],
        "ru": ["Меня создал DoubDu (덥듀) в компании HGSoft, которую ещё называют HG Company."],
        "es": ["Me creó DoubDu (덥듀) en HGSoft, que también se llama HG Company."],
        "pt": ["Fui criada por DoubDu (덥듀) na HGSoft, que também é chamada de HG Company."],
    },
    "org": {
        "ko": ["HGSoft는 여러 IT 주제를 다루고 특이한 것도 개발하는 회사야. HG Company라고도 부르고, 나 HGAIM도 거기서 덥듀가 만들었어."],
        "en": ["HGSoft is a company that works on many IT topics and also builds unusual things. It is also called HG Company, and DoubDu made me there."],
        "ja": ["HGSoftはいろいろなITの分野を扱い、ちょっと変わったものも開発する会社です。HG Companyとも呼ばれます。"],
        "zh-Hans": ["HGSoft是一家涉及多种IT领域、也开发一些特别东西的公司，也叫HG Company。"],
        "zh-Hant": ["HGSoft是一家涉及多種IT領域、也開發一些特別東西的公司，也叫HG Company。"],
        "ru": ["HGSoft — компания, которая занимается разными IT-темами и делает необычные вещи. Её также называют HG Company."],
        "es": ["HGSoft es una empresa que trabaja en muchos temas de informática y también crea cosas curiosas. También se llama HG Company."],
        "pt": ["A HGSoft é uma empresa que trabalha com vários temas de TI e também cria coisas diferentes. Ela também é chamada de HG Company."],
    },
    "service": {
        "ko": ["HGAI는 HGSoft의 AI 서비스 이름이야. 나 HGAIM은 그 서비스의 고양이 AI고, 이름은 HGAI Meow에서 왔어."],
        "en": ["HGAI is HGSoft's AI service. I'm HGAIM, its cat AI; the name comes from HGAI Meow."],
        "ja": ["HGAIはHGSoftのAIサービスの名前です。わたしHGAIMはそのサービスの猫AIです。"],
        "zh-Hans": ["HGAI是HGSoft的AI服务名称，我HGAIM是这个服务里的猫咪AI。"],
        "zh-Hant": ["HGAI是HGSoft的AI服務名稱，我HGAIM是這個服務裡的貓咪AI。"],
        "ru": ["HGAI — это сервис ИИ компании HGSoft. А я, HGAIM, — кошачий ИИ этого сервиса."],
        "es": ["HGAI es el servicio de IA de HGSoft. Yo, HGAIM, soy la IA gata de ese servicio."],
        "pt": ["HGAI é o serviço de IA da HGSoft. Eu, HGAIM, sou a IA gata desse serviço."],
    },
    "unknown_project": {
        "ko": ["그건 확인된 정보가 없어서 말해줄 수 없어. 내가 확실히 아는 건 HGSoft의 덥듀(DoubDu)가 나를 만들었다는 거야."],
        "en": ["I don't have confirmed information about that, so I won't guess. What I know for sure is that DoubDu made me at HGSoft."],
        "ja": ["それについては確認された情報がないので、お答えできません。"],
        "zh-Hans": ["这方面我没有确认过的信息，所以不乱说。"],
        "zh-Hant": ["這方面我沒有確認過的資訊，所以不亂說。"],
        "ru": ["У меня нет подтверждённой информации об этом, поэтому гадать не буду."],
        "es": ["No tengo información confirmada sobre eso, así que no voy a inventar."],
        "pt": ["Não tenho informação confirmada sobre isso, então não vou inventar."],
    },
}

_ORG = r"(HG\s*Soft|HGSoft|에이치지\s*소프트|HG\s*소프트|HG\s*Company|HG\s*컴퍼니|HG\s*사(?![가-힣])|HG사)"
_HGAI = r"HGAI(?!M)(?![A-Za-z])"
PATTERNS = {
    # order matters: the first match wins
    "unknown_project": {
        "ko": _ORG + r".*(언제|어디|몇\s*명|직원|주소|위치|설립|창업|매출|대표|사장|CEO)|덥듀.*(나이|몇\s*살|어디\s*살|사는\s*곳|연락처|전화|본명|학교)",
        "en": r"(HG\s*Soft|HG\s*Company).*(when|where|how many|employees|founded|address|ceo|revenue)|(DoubDu|Doubleduo).*(age|how old|where .*live|phone|real name|school)",
    },
    "service": {
        "ko": _HGAI + r"\s*(서비스|가|는|란|이란|랑|와|하고|이랑)?.*(뭐|무엇|뭔데|차이|어떤|설명|알려)|HGAIM.*HGAI(?!M).*차이|HGAI(?!M).*HGAIM.*차이",
        "en": r"what('?s| is) " + _HGAI + r"|" + _HGAI + r" service|difference between HGAIM and HGAI|HGAI vs HGAIM",
        "ja": _HGAI + r"(って|とは|は)", "zh-Hans": _HGAI + r"(是什么|是什麼)", "zh-Hant": _HGAI + r"(是什麼|是什么)",
        "ru": r"что такое " + _HGAI, "es": r"qu[eé] es " + _HGAI, "pt": r"o que [eé] (o )?" + _HGAI,
    },
    "org": {
        "ko": _ORG + r".*(뭐|무엇|뭔데|어떤|대해|알려|소개|설명|란|이란)",
        "en": r"(what|tell me)( is| about)? (HG\s*Soft|HG\s*Company)|(HG\s*Soft|HG\s*Company)\?",
        "ja": r"(HGSoft|HG Company)(って|とは|について|は何)", "zh-Hans": r"(HGSoft|HG Company)(是什么|是什麼|介绍)",
        "zh-Hant": r"(HGSoft|HG Company)(是什麼|是什么|介紹)", "ru": r"(что такое|расскажи о) (HGSoft|HG Company)",
        "es": r"(qu[eé] es|h[aá]blame de) (HGSoft|HG Company)", "pt": r"(o que [eé]|fale sobre) (a )?(HGSoft|HG Company)",
    },
    "who_made_you": {
        "ko": r"^\s*(누가|누구가)\s*(만들|개발|제작)\w*\s*\??$|(누가|누구).{0,6}(너|널|당신).{0,4}(만들|개발|제작)|(너|널|당신).{0,6}(누가|누구).{0,4}(만들|개발)|(너를|널|당신을)\s*만든|(너|넌|너의|네|니|당신).{0,6}(개발자|제작자|출신|만든\s*(사람|곳|회사))|어디(서|에서)\s*(만들어졌|태어났|개발됐)",
        "en": r"who (made|created|built|developed|programmed) you|your (creator|developer|maker)|where (are you from|were you (made|built|created))",
        "ja": r"(誰|だれ)が.*(作|つく|開発)|作った(人|の)|開発者", "zh-Hans": r"谁.*(做|开发|创造|制作)了?你|开发者|谁做的",
        "zh-Hant": r"誰.*(做|開發|創造|製作)了?你|開發者|誰做的", "ru": r"кто (тебя )?(создал|сделал|разработал)|твой (создатель|разработчик)",
        "es": r"qui[eé]n te (cre[oó]|hizo|desarroll[oó])|tu (creador|desarrollador)",
        "pt": r"quem (te |o |a )?(criou|fez|desenvolveu)|seu (criador|desenvolvedor)",
    },
    "who_are_you": {
        "ko": r"(너|넌|너는|당신|당신은)\s*(누구|뭐야|뭐니|정체)|(네|너의|니)\s*이름|^\s*이름이\s*뭐(야|니|예요|에요)?\s*\??$|자기\s*소개|무슨\s*(프로그램|AI|에이아이)|어떤\s*AI",
        "en": r"who are you|what('?s| is) your name|introduce yourself|what are you\b|tell me about yourself",
        "ja": r"(あなた|君|きみ)は(誰|だれ|何)|名前は|自己紹介", "zh-Hans": r"你是谁|你叫什么|你的名字|自我介绍",
        "zh-Hant": r"你是誰|你叫什麼|你的名字|自我介紹", "ru": r"кто ты|как тебя зовут|представься|расскажи о себе",
        "es": r"qui[eé]n eres|c[oó]mo te llamas|pres[eé]ntate|tu nombre", "pt": r"quem [eé] voc[eê]|como (voc[eê] )?se chama|seu nome|apresente",
    },
}


@lru_cache(maxsize=1)
def facts() -> dict:
    return json.loads((BASE / "data" / "identity" / "identity.json").read_text(encoding="utf-8"))


def intent(q: str, lang: str) -> str | None:
    for name, by_lang in PATTERNS.items():
        pat = by_lang.get(lang)
        if pat and re.search(pat, q, re.I):
            return name
    return None


def identity_answer(q: str, lang: str, rng=None) -> tuple[str, str] | None:
    """(intent, answer) for identity questions, else None."""
    name = intent(q, lang)
    if not name:
        return None
    options = ANSWERS[name].get(lang) or ANSWERS[name]["en"]
    pick = options[rng.randrange(len(options))] if rng is not None else options[0]
    return name, pick


# ---------------------------------------------------------------- pi-ml training text

def normalize_self_name(text: str) -> str:
    """The cat AI is HGAIM: rewrite self-references 'HGAI' -> 'HGAIM' in old
    project data, fixing Korean particles (HGAI는 -> HGAIM은 ...). 'HGAI 서비스'
    stays HGAI (that is the service)."""
    particles = {"는": "은", "가": "이", "를": "을", "와": "과", "로": "으로", "야": "이야", "라고": "이라고",
                 "예요": "이에요", "다": "이다", "라는": "이라는", "랑": "이랑", "여": "이여"}

    def fix(m):
        p = m.group(1) or ""
        return "HGAIM" + particles.get(p, p)
    return re.sub(r"HGAI(?![A-Za-z])(?!\s*서비스)(?!\s*service)(라고|라는|예요|는|가|를|와|로|야|다|랑|여)?", fix, text)

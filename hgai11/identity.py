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


# HGSoft projects. Sources: the project's own README (HigraOSe, CUNeural, read 2026-12-18)
# or the owner's list of HGSoft projects (UniBlocks, ArenaSaw: name only; the ArenaSaw
# repository is empty and no UniBlocks documentation was available). Nothing beyond these
# sentences is claimed; data/identity/identity.json lists the sources.
_NODOC = {
    "ko": "{p}는 덥듀(DoubDu)가 만든 HGSoft 프로젝트야. 하지만 무엇을 하는 프로젝트인지 확인된 자료가 없어서 추측하지 않을게.",
    "en": "{p} is an HGSoft project by DoubDu, but I don't have verified documentation about what it does, so I won't guess.",
    "ja": "{p}はDoubDu（덥듀）のHGSoftプロジェクトです。ただ、内容について確認された資料がないので推測はしません。",
    "zh-Hans": "{p}是DoubDu（덥듀）的HGSoft项目，但我没有关于它具体做什么的确认资料，所以不乱猜。",
    "zh-Hant": "{p}是DoubDu（덥듀）的HGSoft專案，但我沒有關於它具體做什麼的確認資料，所以不亂猜。",
    "ru": "{p} — проект HGSoft от DoubDu, но у меня нет проверенных сведений о том, что он делает, поэтому гадать не буду.",
    "es": "{p} es un proyecto de HGSoft de DoubDu, pero no tengo documentación verificada sobre lo que hace, así que no voy a adivinar.",
    "pt": "{p} é um projeto da HGSoft feito por DoubDu, mas não tenho documentação verificada sobre o que ele faz, então não vou adivinhar.",
}
PROJECTS = {
    "higraos": (r"higra\s*os", {
        "ko": ["HigraOSe는 엔트리(Entry) 위에서 만든 운영체제 시뮬레이터야. HGSoft 덥듀(DoubDu)의 오픈소스 HigraOS 프로젝트의 첫 단계이고, 실제로 부팅되는 OS가 아니라 시뮬레이션이야."],
        "en": ["HigraOSe is an operating-system simulator built on Entry. It is the first stage of HigraOS, HGSoft's open-source project led by DoubDu, and it is a simulation, not a bootable OS."],
        "ja": ["HigraOSeはEntry上で作られたOSシミュレーターです。DoubDu（덥듀）が率いるHGSoftのオープンソースプロジェクトHigraOSの第一段階で、起動できるOSではなくシミュレーションです。"],
        "zh-Hans": ["HigraOSe是基于Entry制作的操作系统模拟器，是DoubDu（덥듀）主导的HGSoft开源项目HigraOS的第一阶段。它是模拟器，不是可以启动的系统。"],
        "zh-Hant": ["HigraOSe是以Entry製作的作業系統模擬器，是DoubDu（덥듀）主導的HGSoft開源專案HigraOS的第一階段。它是模擬器，不是可以開機的系統。"],
        "ru": ["HigraOSe — симулятор операционной системы на платформе Entry, первый этап открытого проекта HigraOS от HGSoft под руководством DoubDu. Это симуляция, а не загружаемая ОС."],
        "es": ["HigraOSe es un simulador de sistema operativo hecho en Entry. Es la primera etapa de HigraOS, el proyecto de código abierto de HGSoft dirigido por DoubDu, y es una simulación, no un sistema que arranque."],
        "pt": ["HigraOSe é um simulador de sistema operacional feito no Entry. É a primeira etapa do HigraOS, o projeto de código aberto da HGSoft liderado por DoubDu, e é uma simulação, não um sistema que dá boot."],
    }),
    "cuneural": (r"cu\s*neural", {
        "ko": ["CUNeural은 덥듀(DoubDu)의 강화학습 연구 프로젝트야. PPO로 게임 Casualties: Unknown에서 살아남는 법을 배우는 걸 목표로 하고, 지금까지는 실제 게임이 아니라 모의 환경에서만 검증됐어."],
        "en": ["CUNeural is DoubDu's reinforcement-learning research project. It aims to learn to survive in the game Casualties: Unknown with PPO; so far it has only been tested in a mock environment, not in the real game."],
        "ja": ["CUNeuralはDoubDu（덥듀）の強化学習の研究プロジェクトです。PPOでゲーム「Casualties: Unknown」を生き延びることを目指していて、今のところ実際のゲームではなく模擬環境でのみ検証されています。"],
        "zh-Hans": ["CUNeural是DoubDu（덥듀）的强化学习研究项目，目标是用PPO学会在游戏Casualties: Unknown中生存。目前只在模拟环境中测试过，还没有在真实游戏中验证。"],
        "zh-Hant": ["CUNeural是DoubDu（덥듀）的強化學習研究專案，目標是用PPO學會在遊戲Casualties: Unknown中生存。目前只在模擬環境中測試過，還沒有在真實遊戲中驗證。"],
        "ru": ["CUNeural — исследовательский проект DoubDu по обучению с подкреплением: агент с помощью PPO учится выживать в игре Casualties: Unknown. Пока его проверяли только в макетной среде, а не в настоящей игре."],
        "es": ["CUNeural es el proyecto de investigación de aprendizaje por refuerzo de DoubDu. Busca aprender a sobrevivir en el juego Casualties: Unknown con PPO; por ahora solo se ha probado en un entorno simulado, no en el juego real."],
        "pt": ["CUNeural é o projeto de pesquisa de aprendizado por reforço de DoubDu. O objetivo é aprender a sobreviver no jogo Casualties: Unknown com PPO; até agora só foi testado em um ambiente simulado, não no jogo real."],
    }),
    "uniblocks": (r"uni\s*blocks?", {k: [v.format(p="UniBlocks")] for k, v in _NODOC.items()}),
    "arenasaw": (r"arena\s*saw", {k: [v.format(p="ArenaSaw")] for k, v in _NODOC.items()}),
}
for _name, (_pat, _answers) in PROJECTS.items():
    ANSWERS["project_" + _name] = _answers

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
        "ja": r"(誰|だれ)が.{0,8}(あなた|きみ|君|お前)を.{0,8}(作|つく|開発)|(あなた|きみ|君|お前)を(作|つく|開発)|(あなた|きみ|君|お前)の開発者|開発者は(誰|だれ)|^\s*(誰|だれ)が(作|つく|開発)\w{0,6}\s*[？?]?\s*$", "zh-Hans": r"谁.*(做|开发|创造|制作)了?你|开发者|谁做的",
        "zh-Hant": r"誰.*(做|開發|創造|製作)了?你|開發者|誰做的", "ru": r"кто (тебя )?(создал|сделал|разработал)|твой (создатель|разработчик)",
        "es": r"qui[eé]n te (cre[oó]|hizo|desarroll[oó])|tu (creador|desarrollador)",
        "pt": r"quem (te |o |a )?(criou|fez|desenvolveu)|seu (criador|desenvolvedor)",
    },
    "who_are_you": {
        "ko": r"(너|넌|너는|당신|당신은)\s*(누구|뭐야|뭐니|정체)|(네|너의|니)\s*이름|^\s*이름이\s*뭐(야|니|예요|에요)?\s*\??$|자기\s*소개|무슨\s*(프로그램|AI|에이아이|모델)|어떤\s*(AI|모델)",
        "en": r"who are you|what('?s| is) your name|introduce yourself|what are you\b|tell me about yourself|(what|which) (kind of )?(ai )?model are you|what model is this",
        "ja": r"(あなた|君|きみ)は(誰|だれ|何者)|(あなた|君|きみ)は何(なの|ですか)?\s*[？?]?\s*$|(あなた|君|きみ)の名前|^\s*(お)?名前は\s*[？?]?\s*$|自己紹介", "zh-Hans": r"你(到底|究竟)?是谁(?!.{0,3}(开发|做|创造|制作))|你叫什么|你的名字|自我介绍",
        "zh-Hant": r"你(到底|究竟)?是誰(?!.{0,3}(開發|做|創造|製作))|你叫什麼|你的名字|自我介紹", "ru": r"кто ты|как тебя зовут|представься|расскажи о себе",
        "es": r"qui[eé]n eres|c[oó]mo te llamas|pres[eé]ntate|tu nombre", "pt": r"quem [eé] voc[eê]|como (voc[eê] )?se chama|seu nome|apresente",
    },
}


# Structural fallbacks, tried after PATTERNS: a second-person reference to the assistant together
# with a maker/company word (who_made_you) or a name word (who_are_you). They cover phrasings the
# lists above do not ("Which developer made you?", "你是被谁开发出来的？", "¿De qué empresa eres?")
# without listing sentences; a maker word alone ("make me a sandwich") is not enough.
STRUCTURAL = {
    # each needs: a second-person reference + an identity question word + a maker/company/name word
    "who_made_you": {
        "ko": r"^(?=.*(너|널|당신|네가|니가))(?=.*(누가|누구|누군|어디|어느|무슨\s*회사|회사\s*이름|개발자|제작자))(?=.*(개발|만들|만든|제작|회사|나왔|출신))",
        "en": r"\b(who|which|what)\b.{0,30}\b(made|created|built|developed|designed|programmed|trained)\s+you\b|\byour\s+(creator|developer|developers|maker|author)\b|\b(which|what)\s+(company|team|organi[sz]ation)\b.{0,20}\b(are\s+you\s+from|made\s+you|built\s+you|developed\s+you|do\s+you\s+belong)",
        "ja": r"^(?=.*(あなた|きみ|君|お前))(?=.*(誰|だれ|どこ|どの|開発者|作った人))(?=.*(作|つく|開発|製作|会社))",
        "zh-Hans": r"^(?=.*你)(?=.*(谁|哪|什么公司))(?=.*(开发|做|创造|制作|公司|出来))",
        "zh-Hant": r"^(?=.*你)(?=.*(誰|哪|什麼公司))(?=.*(開發|做|創造|製作|公司|出來))",
        "ru": r"^(?=.*\b(тебя|тебе|твой|твоя|твоего|вас|ваш)\b)(?=.*\b(кто|какая|какой|какие|чей|чья)\b)(?=.*(созда|сдела|разработ|компани))",
        "es": r"\b(qui[eé]n|qu[eé])\b.{0,25}\bte\s+(cre[oó]|hizo|desarroll[oó]|program[oó]|constru[yi][oó])|\bte\s+(creó|desarrolló|programó|construyó)\b|\btu\s+(creador|desarrollador)\b|\bde\s+qu[eé]\s+(empresa|compañía)\s+eres|\b(eres|vienes)\s+de\s+qu[eé]\s+(empresa|compañía)",
        "pt": r"\bquem\b.{0,25}\b(te|o|a)\s+(criou|fez|desenvolveu|programou)|\b(seu|sua|teu|tua)\s+(criador|desenvolvedor)\b|\bde\s+qual\s+(empresa|companhia)\s+(voc[eê]|tu)\s+[eé]|voc[eê]\s+[eé]\s+de\s+qual\s+(empresa|companhia)",
    },
    "who_are_you": {
        "ko": r"(너|넌|너는|네|니|당신|당신은|당신의|너의)\s*.{0,4}이름(이|은)?\s*(뭐|무엇|어떻게|뭐였|알려)",
        "en": r"\bwhat\b.{0,15}\byour\s+name\b|\bwhat\s+(are\s+you|you\s+are)\s+called\b|\bwhat\s+(do|should)\s+(i|people|they)\s+call\s+you\b",
        "ja": r"(あなた|きみ|君|お前)(の名前|は何という|はなんていう|はなんて名前)",
        "ru": r"(как(ое|ая|ой)?|скажи).{0,20}(тво[её]\s+имя|у\s+тебя\s+имя|тебя\s+зовут|ты\s+называешься)|как\s+называется.{0,30}\bты\b",
        "es": r"\b(cu[aá]l|dime)\b.{0,15}\btu\s+nombre\b|\bc[oó]mo\s+te\s+(llamas|llaman|dicen)\b",
        "pt": r"\b(qual|diga|me\s+diga)\b.{0,15}\b(seu|teu)\s+nome\b|\bcomo\s+(voc[eê]\s+)?se\s+chama\b|\bcomo\s+te\s+chamam\b",
    },
}


@lru_cache(maxsize=1)
def facts() -> dict:
    return json.loads((BASE / "data" / "identity" / "identity.json").read_text(encoding="utf-8"))


def intent(q: str, lang: str) -> str | None:
    for name, (pat, _) in PROJECTS.items():
        if re.search(pat, q, re.I):
            return "project_" + name
    for name, by_lang in PATTERNS.items():
        pat = by_lang.get(lang)
        if pat and re.search(pat, q, re.I):
            return name
    for name, by_lang in STRUCTURAL.items():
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
    out = re.sub(r"HGAI(?![A-Za-z])(?!\s*서비스)(?!\s*service)(라고|라는|예요|는|가|를|와|로|야|다|랑|여)?", fix, text)
    return fix_service_name(out) if out != text else out


_SERVICE = r"(?:서비스|service|サービス|服务|服務|сервис|servicio|serviço)"
_AS_SERVICE = re.compile(
    r"HGAIM(은)(?=\s*HGSoft의 AI 서비스)|"
    r"HGAIM(?=(?:, | is | es | é | — это | — |は|是)(?:el |o |the )?(?:HGSoft(?:'s |の|的)AI ?)?" + _SERVICE + r")|"
    r"(?<=AI 서비스 )HGAIM|(?<=AI service )HGAIM|(?<=AIサービス)HGAIM|(?<=AI服[务務])HGAIM|"
    r"(?<=сервисе ИИ )HGAIM|(?<=сервис ИИ )HGAIM|(?<=servicio de IA )HGAIM|(?<=serviço de IA )HGAIM")


def fix_service_name(text: str) -> str:
    """HGAI is the service and HGAIM the cat in it. normalize_self_name turned every "HGAI" into "HGAIM"
    unless the word service came right after it, so "HGAI is HGSoft's AI service, and I, HGAIM, ..." became
    "HGAIM is HGSoft's AI service": the built SFT data taught the wrong relation (found 2026-12-27)."""
    return _AS_SERVICE.sub(lambda m: "HGAI는" if m.group(1) else "HGAI", text)

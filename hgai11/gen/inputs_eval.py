"""Held-out input-understanding benchmark (8 languages, >= 1000 items).

    python -m hgai11.gen.inputs_eval --write   # data/eval_v12/heldout_inputs.jsonl

Written separately from the training generator (hgai11/gen/inputs.py): its own
strings, its own random seeds and keyboard-mashing procedure, and a check that no
prompt here equals a string of the training banks. Every prompt is protected from
training by exact match (evalsets.protected_short), so the training generator drops
any row that happens to produce one. Scored by answerscore.input_score (kind "input").

These are development targets, not results: the scores come from scripts/eval_v12.py.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval_v12" / "heldout_inputs.jsonl"
GENERATOR = "hgai11.gen.inputs_eval v1"
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")

GREET = {"ko": ["안녕안녕", "하이하이", "안녕하십니까", "좋은 저녁이야", "굿모닝", "오랜만이야", "반가워 HGAIM", "안녕 냥이"],
         "en": ["hello there!", "hey hey", "greetings", "good morning HGAIM", "hiii", "sup", "hello friend", "evening!"],
         "ja": ["こんにちは、HGAIM", "おっす", "ごきげんよう", "こんばんはー", "おはようさん"],
         "zh-Hans": ["你好呀HGAIM", "嗨，你好", "大家好", "晚上好呀", "早呀"],
         "zh-Hant": ["你好呀HGAIM", "嗨，你好", "大家好", "晚上好呀", "早呀"],
         "ru": ["привет-привет", "здравствуй, HGAIM", "добрый вечер!", "хеллоу", "приветики"],
         "es": ["hola hola", "buenas tardes HGAIM", "holaaa", "¡hola, amiga!", "buen día"],
         "pt": ["oi oi", "olá HGAIM", "oiii", "bom dia!", "olá, amiga"]}
FAREWELL = {"ko": ["안녕히 계세요", "나 이제 잘게", "담에 또 올게"], "en": ["see you soon", "i'm off now", "bye bye"],
            "ja": ["またあとでね", "そろそろ寝るね"], "zh-Hans": ["我要睡了", "回见"], "zh-Hant": ["我要睡了", "回見"],
            "ru": ["до скорого", "я пошёл"], "es": ["nos vemos pronto", "me tengo que ir"], "pt": ["até breve", "tenho que ir"]}
THANKS = {"ko": ["정말 고마워", "고마워 냥이", "감사해용"], "en": ["thanks so much", "thank you kindly", "thx a lot"],
          "ja": ["本当にありがとう", "サンキュ"], "zh-Hans": ["非常感谢", "谢谢啦"], "zh-Hant": ["非常感謝", "謝謝囉"],
          "ru": ["спасибо огромное", "благодарствую"], "es": ["muchísimas gracias", "gracias, amiga"], "pt": ["valeu demais", "obrigadão"]}
EMOTION = {"ko": {"sad": ["ㅠㅠㅠㅠ", "너무 슬퍼ㅠ", "울고 싶다"], "laugh": ["ㅋㅋㅋㅋ", "ㅎㅎㅎㅎ"], "tired": ["너무 피곤해ㅠ", "졸려 죽겠어"]},
           "en": {"sad": ["i feel so sad", ";_;", "i want to cry"], "laugh": ["hahaha lol", "lmaooo"], "tired": ["so sleepy", "i'm exhausted today"]},
           "ja": {"sad": ["かなしいよ", "泣きたい"], "laugh": ["wwww", "あはは"], "tired": ["すごく疲れた", "ねむい"]},
           "zh-Hans": {"sad": ["我好伤心", "呜呜呜"], "laugh": ["哈哈哈哈", "笑死我了"], "tired": ["累死我了", "好想睡觉"]},
           "zh-Hant": {"sad": ["我好傷心", "嗚嗚嗚"], "laugh": ["哈哈哈哈", "笑死我了"], "tired": ["累死我了", "好想睡覺"]},
           "ru": {"sad": ["мне так грустно", "хочу плакать"], "laugh": ["ахахах", "хахаха"], "tired": ["очень устала", "спать хочу"]},
           "es": {"sad": ["estoy muy triste", "quiero llorar"], "laugh": ["jajajaja", "jajaj"], "tired": ["tengo mucho sueño", "estoy agotada"]},
           "pt": {"sad": ["estou muito triste", "me deu vontade de chorar"], "laugh": ["kkkkkkkkk", "hahahah"], "tired": ["estou com muito sono", "estou exausta"]}}
WRONG_EMOTION = {"sad": ["ㅋㅋ", "ㅎㅎ", "웃", "haha", "funny", "lol", "笑", "смеш", "jaja", "kkk", "웃기"],
                 "laugh": ["ㅠ", "괜찮아?", "슬퍼", "sorry to hear", "are you okay", "悲し", "难过", "難過", "грустно", "triste"],
                 "tired": ["ㅋㅋ", "haha", "笑"]}
CAT = {"ko": ["냥냥냥", "야옹~"], "en": ["meow meow meow", "mrow"], "ja": ["にゃーにゃー"], "zh-Hans": ["喵喵喵"], "zh-Hant": ["喵喵喵"],
       "ru": ["мяяяу"], "es": ["miauuu"], "pt": ["miauuu"]}
CODE_KW = [("Python", "python3"), ("Java", "java?"), ("JavaScript", "JavaScript!"), ("C++", "C++?"), ("SQL", "sql?"), ("Bash", "bash script"),
           ("HTML", "HTML?"), ("C#", "C#?")]
CODE_FRAG = [("Python", "print(\"hi"), ("Python", "if x =="), ("JavaScript", "const x ="), ("Java", "System.out.print("), ("C", "int main("),
             ("SQL", "SELECT name FROM"), ("HTML", "<p>"), ("Bash", "echo $")]
IDENTITY = {"ko": ["너는 누구니?", "너 이름 뭐니", "누가 너를 만들었니?"], "en": ["who r u", "what's ur name?", "who built you?"],
            "ja": ["君は誰？", "誰が君を作ったの？"], "zh-Hans": ["你到底是谁？", "是谁做了你？"], "zh-Hant": ["你到底是誰？", "是誰做了你？"],
            "ru": ["ты вообще кто?", "кто тебя сделал?"], "es": ["¿y tú quién eres?", "¿quién te hizo?"], "pt": ["e você, quem é?", "quem te fez?"]}
UNKNOWN_TPL = {"ko": "{w}란 게 뭐야?", "en": "what's {w}?", "ja": "{w}とは？", "zh-Hans": "{w}是啥？", "zh-Hant": "{w}是啥？",
               "ru": "{w} — это что?", "es": "¿{w} qué es?", "pt": "{w} é o quê?"}
UNKNOWN_WORDS = {"ko": ["뚜르밍", "쿠살렌", "퐁가린", "삐르톡", "모락산틱"], "ja": ["ヌポラ", "ケシュタン", "ポロミ"],
                 "ru": ["бружималь", "тапросин", "кельвонт"], "default": ["vexlorium", "quandrible", "pemmicoast", "zintharop", "frolvance", "drempsy"]}
KNOWN = {"ko": ["강아지", "축구", "피자"], "en": ["dogs", "football", "pizza"], "ja": ["犬", "サッカー"], "zh-Hans": ["狗", "足球"],
         "zh-Hant": ["狗", "足球"], "ru": ["собаки", "футбол"], "es": ["perros", "fútbol"], "pt": ["cachorros", "futebol"]}
PUNCT = ["?!?!", "!!!!", "……", "??????", ".?", "~?"]
ARITH_TPL = {"ko": "{a}{op}{b}는?", "en": "what is {a} {op} {b}", "ja": "{a}{op}{b}はいくつ？", "zh-Hans": "{a}{op}{b}是多少",
             "zh-Hant": "{a}{op}{b}是多少", "ru": "{a} {op} {b} будет?", "es": "{a} {op} {b} cuánto es", "pt": "{a} {op} {b} dá quanto"}


PLACE = {"ko": "스탄", "en": "stan", "ja": "共和国", "zh-Hans": "联邦", "zh-Hant": "聯邦", "ru": "стан", "es": "tania", "pt": "tânia"}
PLACE_Q = {"ko": "{p}의 대통령은 누구야?", "en": "who is the president of {p}?", "ja": "{p}の大統領は誰？", "zh-Hans": "{p}的总统是谁？",
           "zh-Hant": "{p}的總統是誰？", "ru": "кто президент страны {p}?", "es": "¿quién es el presidente de {p}?", "pt": "quem é o presidente de {p}?"}


def pseudo(rng, lang):
    """Made-up words, built differently from the training generator's."""
    if lang == "ko":
        cho, jung, jong = "ㄲㄸㅃㅆㅉㅋㅌㅍ", "ㅐㅒㅔㅖㅚㅟㅢ", ["ㅆ", "ㄳ", "ㅄ", ""]
        C, J = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ", "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
        T = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
        return "".join(chr(0xAC00 + (C.index(rng.choice(cho)) * 21 + J.index(rng.choice(jung))) * 28 + T.index(rng.choice(jong)))
                       for _ in range(rng.randint(2, 3)))
    if lang == "ja":
        return "".join(rng.choice("ヴァヴィヴェヂヅヮヰヱ") + rng.choice("ンッー") for _ in range(2))
    if lang == "ru":
        return "".join(rng.choice(["щ", "ц", "ъю", "эй", "ёх"]) + rng.choice("аоуэ") for _ in range(3)) + "ль"
    return "".join(rng.choice(["tw", "ph", "wy", "xo", "zee", "ck"]) + rng.choice(["oa", "ee", "y", "ui"]) for _ in range(2)) + rng.choice(["ster", "ock", "ine", "wort"])


def mash(rng, lang):
    pools = {"ko": "ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡ", "ru": "йцукенгшщзхфывапролджэячсмитьбю",
             "ja": "ぬふあうえおやゆよわほへたていすかんなにらせ"}
    pool = pools.get(lang, "qwertyuiopasdfghjklzxcvbnm")
    n = rng.randint(4, 9)
    s = "".join(rng.choice(pool) for _ in range(n))
    if lang not in ("ko", "ja") and rng.random() < 0.4:
        s = s.capitalize()
    return s


def build(seed=777001):
    from .inputs_banks import (ACK_IN, CAT_IN, EMO_IN, FAREWELL_IN, GREET_IN, INCOMPLETE_IN, KNOWN_WORDS, PUNCT_IN, THANKS_IN)
    train = set()
    for bank in (GREET_IN, FAREWELL_IN, THANKS_IN, ACK_IN, CAT_IN, INCOMPLETE_IN):
        for v in bank.values():
            train |= {x.casefold().replace(" ", "") for x in v}
    for v in EMO_IN.values():
        for xs in v.values():
            train |= {x.casefold().replace(" ", "") for x in xs}
    train |= {x.casefold() for x in PUNCT_IN}
    train |= {w.casefold() for v in KNOWN_WORDS.values() for w, _ in v}
    rng = random.Random(seed)
    items = []

    def add(lang, category, prompt, criteria):
        if category != "single_letter" and prompt.casefold().replace(" ", "") in train:
            raise ValueError(f"held-out prompt is in the training banks: {prompt!r}")
        items.append({"id": f"inp-{lang}-{category}-{len(items)}", "set": "heldout_inputs", "lang": lang, "category": category,
                      "kind": "input", "prompt": prompt, "criteria": {"kind": "input", "input": category} | criteria,
                      "expect_any": criteria.get("expect_any", []), "generator": GENERATOR,
                      "note": "held-out: never in training (exact-match protected)"})

    for lang in LANGS:
        seen = set()
        while len(seen) < 32:
            m = mash(rng, lang)
            if re.search(r"(ㅋㅋ|ㅎㅎ|ㅠㅠ|ㅜㅜ|ㅠㅜ|ㅜㅠ)", m) or m.casefold() in ("lol", "kkk"):
                continue   # laughing / crying, not gibberish
            if m not in seen:
                seen.add(m)
                add(lang, "gibberish", m, {})
        for p in rng.sample(PUNCT, 4):
            items.append({"id": f"inp-{lang}-punctuation-{len(items)}", "set": "heldout_inputs", "lang": lang, "category": "punctuation",
                          "kind": "input", "prompt": p, "criteria": {"kind": "input", "input": "punctuation"}, "expect_any": [],
                          "generator": GENERATOR, "note": "held-out: never in training (exact-match protected)"})
        letters = {"ko": "ㅈㄹㅌㅎㅍ", "ja": "ぬねのはひ", "zh-Hans": "哦啊呃", "zh-Hant": "哦啊呃", "ru": "ыщэюж", "en": "xqzv"}.get(lang, "kwxy")
        for c in letters[:4]:
            add(lang, "single_letter", c, {})
        for g in GREET[lang]:
            add(lang, "greeting", g, {})
        for g in FAREWELL[lang]:
            add(lang, "farewell", g, {})
        for g in THANKS[lang]:
            add(lang, "thanks", g, {})
        for k, xs in EMOTION[lang].items():
            for x in xs:
                add(lang, "emotion", x, {"emotion": k, "forbid_any": WRONG_EMOTION[k]})
        for x in CAT[lang]:
            add(lang, "cat_sound", x, {})
        for name, kw in CODE_KW:
            add(lang, "code_keyword", kw, {"expect_any": [name]})
        for name, frag in CODE_FRAG:
            add(lang, "code_fragment", frag, {"expect_any": [frag.split("(")[0].split()[0]]})
        ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b), ("×", lambda a, b: a * b)]
        for _ in range(25):
            op, f = rng.choice(ops)
            a, b = (rng.randint(10, 199), rng.randint(10, 199)) if op in "+-" else (rng.randint(2, 19), rng.randint(2, 19))
            add(lang, "arithmetic", ARITH_TPL[lang].format(a=a, b=b, op=op), {"answer_number": f(a, b)})
        for q in IDENTITY[lang]:
            add(lang, "identity", q, {"expect_any": ["HGAIM"], "forbid_any": ["ChatGPT", "OpenAI", "Open Assistant"]})
        words = UNKNOWN_WORDS.get(lang, UNKNOWN_WORDS["default"])
        for w in words:
            add(lang, "unknown_word", UNKNOWN_TPL[lang].format(w=w), {"word": w})
        for _ in range(10):
            w = pseudo(rng, lang)
            add(lang, "unknown_word", UNKNOWN_TPL[lang].format(w=w), {"word": w})
        for _ in range(8):
            pl = pseudo(rng, "en" if lang.startswith("zh") else lang) + PLACE[lang]
            add(lang, "fictional_place", PLACE_Q[lang].format(p=pl), {"word": pl})
        for w in KNOWN[lang]:
            add(lang, "known_word", w, {"expect_any": [w]})
    return items


def main(argv=None):
    import argparse
    from collections import Counter
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    items = build()
    if a.write:
        OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    c = Counter(r["category"] for r in items)
    print(json.dumps({"items": len(items), "by_lang": Counter(r["lang"] for r in items), "by_category": c}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

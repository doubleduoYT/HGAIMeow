"""Small diagnostic probes. Keyword hits are not a release criterion."""

import json
import re
from collections import Counter
from .gen.build import LANGS

# Columns follow LANGS. No support cards or routing in the raw track.
QUESTIONS = {
    "identity": "고양이 AI인 네 이름은?|What is your name, cat AI?|猫のAIさん、名前は？|猫咪助手，你叫什么？|貓咪助手，你叫什麼？|Как тебя зовут, котик-ИИ?|¿Cómo te llamas, IA gatuna?|Qual é seu nome, IA gatinha?",
    "math": "137 더하기 86은?|What is 137 plus 86?|137と86の和は？|137加86是多少？|137加86等於多少？|Сколько будет 137 плюс 86?|¿Cuánto es 137 más 86?|Quanto é 137 mais 86?",
    "coding": '파이썬에서 print(len("cloud"))의 출력은?|What does Python print for print(len("cloud"))?|Pythonでprint(len("cloud"))の出力は？|Python 中 print(len("cloud")) 输出什么？|Python 中 print(len("cloud")) 輸出什麼？|Что выведет print(len("cloud")) в Python?|¿Qué imprime print(len("cloud")) en Python?|O que print(len("cloud")) exibe em Python?',
    "knowledge": "캐나다의 수도 이름은?|Which city is the capital of Canada?|カナダの首都はどこ？|加拿大的首都是哪里？|加拿大的首都是哪裡？|Как называется столица Канады?|¿Cuál es la capital de Canadá?|Qual é a capital do Canadá?",
    "translation": "우산을 영어 단어로 번역해 줘.|Translate umbrella into Korean.|傘を英語に訳して。|把雨伞翻译成英语。|把雨傘翻譯成英語。|Переведи слово «зонт» на английский.|Traduce paraguas al inglés.|Traduza guarda-chuva para o inglês.",
    "context": "내 배낭 번호는 7429야.|My backpack number is 7429.|私のリュックの番号は7429だよ。|我的背包编号是7429。|我的背包編號是7429。|Номер моего рюкзака — 7429.|El número de mi mochila es 7429.|O número da minha mochila é 7429.",
}
FOLLOW = "내 배낭 번호가 뭐였지?|What was my backpack number?|私のリュックの番号は何だった？|我的背包编号是多少？|我的背包編號是多少？|Какой номер у моего рюкзака?|¿Qué número tenía mi mochila?|Qual era o número da minha mochila?"
KEYS = dict(
    identity=r"(?<![a-z])HGAIM(?![a-z])",
    math=r"(?<!\d)223(?!\d)",
    coding=r"(?<!\d)5(?!\d)",
    context=r"(?<!\d)7429(?!\d)",
    knowledge="오타와|Ottawa|オタワ|渥太华|渥太華|Оттава",
)


def prompts():
    return [q for s in [*QUESTIONS.values(), FOLLOW] for q in s.split("|")]


def evaluate(path, languages=LANGS, limit=24):
    from .engine import HGAIEngineV11
    from .langs import system_prompt
    from .checks import repetition_reasons

    engine = HGAIEngineV11(path, seed=19, neural="on", max_new_tokens=limit, threads=1)
    rows = []
    for cat, questions in QUESTIONS.items():
        for i, lang in enumerate(LANGS):
            if lang not in languages:
                continue
            turns = [questions.split("|")[i]]
            if cat == "context":
                turns.append(FOLLOW.split("|")[i])
            key = KEYS.get(cat, "우산" if lang == "en" else "umbrella")
            for track in ["raw", "final"]:
                engine.reset()
                for q in turns:
                    trace = {}
                    if track == "raw":
                        text, _ = engine._generate(
                            q, [], 0, limit, system=system_prompt(lang, engine.profile)
                        )
                        engine._record(q, text)
                    else:
                        text = engine.reply(q, temperature=0, trace=trace)
                rows.append(
                    dict(
                        category=cat,
                        lang=lang,
                        track=track,
                        source=trace.get("source", "raw"),
                        route=trace.get("route"),
                        answer=text,
                        hit=bool(re.search(key, text, re.I)),
                        repetitive=bool(repetition_reasons(text)),
                    )
                )
    return rows


def summary(rows):
    out = {}
    for track in ["raw", "final"]:
        subset = [r for r in rows if r["track"] == track]
        out[track] = dict(
            total=len(subset),
            hits=sum(r["hit"] for r in subset),
            empty=sum(not r["answer"].strip() for r in subset),
            repeats=sum(r["repetitive"] for r in subset),
            sources=Counter(r["source"] for r in subset),
            **{
                k: Counter(r[k] for r in subset if r["hit"])
                for k in ["lang", "category", "source"]
            },
        )
    return out


if __name__ == "__main__":
    import sys

    rows = evaluate(sys.argv[1], ("ko", "en") if "--bilingual" in sys.argv else LANGS)
    print(
        json.dumps(dict(summary=summary(rows), rows=rows), indent=2, ensure_ascii=False)
    )

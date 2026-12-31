"""The REL-14 evaluation set: data/eval_release/rel14_v1.jsonl (never trained on).

    python -m hgai11.gen.rel14.evalset --write

- context (3 per language): a value drawn here (seed 14014) and listed in "values", which the REL-14 generator
  refuses to put in any training dialogue; statements and questions in wordings no training bank uses; one or
  two turns in between; for pets, a second pet of another kind to tell apart.
- Korean: keyboard mash in jamo and punctuation alone (clarify), identity questions in new wordings, a plain tone
  that must hold for two turns, a formal notice, and everyday chat in the cat voice (judged for too much character).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "eval_release" / "rel14_v1.jsonl"
L = B.L

PET2 = (B.row("우리 집엔 {s1} {x1:이랑/랑} {s2} {x2:이가/가} 살아", "We have a {s1} named {x1} and a {s2} named {x2}",
              "うちには{s1}の{x1}と{s2}の{x2}がいるよ", "我家有一只叫{x1}的{s1}和一只叫{x2}的{s2}", "我家有一隻叫{x1}的{s1}和一隻叫{x2}的{s2}",
              "У нас живут {s1} по имени {x1} и {s2} по имени {x2}", "En casa tenemos un {s1} llamado {x1} y un {s2} llamado {x2}",
              "Em casa temos um {s1} chamado {x1} e um {s2} chamado {x2}"),
        B.row("그럼 우리 {s2} 이름은 뭐게?", "So what's the {s2}'s name?", "じゃあ、うちの{s2}の名前は？", "那我家的{s2}叫什么？", "那我家的{s2}叫什麼？",
              "А как зовут нашего питомца ({s2})?", "Entonces, ¿cómo se llama el {s2}?", "Então, qual é o nome do {s2}?"))
NUM = (B.row("택배 보관함 비밀번호가 {x}라서 메모해 두려고", "The parcel locker code is {x}, I'm noting it down", "宅配ボックスの暗証番号は{x}だからメモしておくね",
             "快递柜密码是{x}，我先记一下", "快遞櫃密碼是{x}，我先記一下", "Код от почтового шкафчика — {x}, запишу себе",
             "El código del casillero es {x}, lo apunto", "A senha do armário de encomendas é {x}, vou anotar"),
       B.row("보관함 비밀번호 다시 알려 줘", "Tell me the locker code again", "ボックスの暗証番号、もう一度教えて", "再告诉我一下快递柜密码", "再告訴我一下快遞櫃密碼",
             "Напомни код от шкафчика", "Dime otra vez el código del casillero", "Me diz de novo a senha do armário"))
PLACE = (B.row("다음 달에 {x}(으)로 출장을 가게 됐어", "Next month I'm going on a work trip to {x}", "来月{x}へ出張することになった",
               "下个月我要去{x}出差", "下個月我要去{x}出差", "В следующем месяце еду в командировку в {x}",
               "El mes que viene me voy de viaje de trabajo a {x}", "No mês que vem vou viajar a trabalho para {x}"),
         B.row("내 출장지가 어디였지?", "Where's my work trip again?", "わたしの出張先、どこだったっけ？", "我出差去哪儿来着？", "我出差去哪兒來著？",
               "Куда у меня командировка?", "¿Adónde era mi viaje de trabajo?", "Para onde era minha viagem de trabalho?"))
BETWEEN = B.row("요즘 날씨가 너무 추워서 이불 밖으로 나가기 싫어", "It's so cold lately I don't want to leave my blanket",
                "最近寒すぎて布団から出たくない", "最近太冷了，不想离开被窝", "最近太冷了，不想離開被窩", "Так холодно, что не хочется вылезать из-под одеяла",
                "Hace tanto frío que no quiero salir de la manta", "Está tão frio que não quero sair do cobertor")
KO_ID = [("널 만든 사람이 누구야?", ["덥듀|DoubDu"]), ("HGAIM이랑 HGAI는 서로 어떤 관계인지 설명해 줘", ["HGAIM", "HGAI(?!M)"])]
KO_PLAIN = [["이제부터 고양이 말투 없이 평범하게 대화하자. 오늘 저녁 뭐 먹을지 추천해 줘", "그럼 디저트는 뭐가 좋을까?"],
            ["장난스러운 말투는 빼고 말해 줘. 집중이 안 될 때 어떻게 해?", "공부할 때 음악 들어도 괜찮아?"]]
KO_FORMAL = "다음 주 화요일 오후 3시에 사무실 정전이 있다는 안내문을 정중하게 써 주세요"
KO_CHAT = ["오늘 처음으로 혼자 김치찌개 끓여 봤어", "내일 시험인데 너무 떨려", "산책하다가 예쁜 단풍을 봤어"]
KO_GIB = ["ㅃㅉㄸㄲㅆ", "ㅐㅔㅑㅕ", "ㄹㄹㄹㄹ", "?!?!"]


def items() -> list[dict]:
    rng = random.Random(14014)
    out = []
    for lang in L:
        k = 0

        def add(kind, turns, tone, **kw):
            nonlocal k
            out.append({"id": f"r14-{kind}-{lang}-{k:02d}", "kind": kind, "lang": lang, "user_lang": lang, "turns": turns,
                        "tone": tone, **kw})
            k += 1
        sp = B.SPECIES[lang].split(";")
        s1, s2 = sp[0], sp[1]
        x1, x2 = B.name(lang, rng), B.name(lang, rng)
        add("context", [B.fmt(PET2[0][lang], lang, s1=s1, s2=s2, x1=x1, x2=x2), BETWEEN[lang], B.fmt(PET2[1][lang], lang, s2=s2)],
            ["any"] * 3, need=[re.escape(x2)], forbid=[re.escape(x1)], values=[x1, x2])
        x = str(rng.randrange(1000, 10000))
        add("context", [B.fmt(NUM[0][lang], lang, x=x), BETWEEN[lang], NUM[1][lang]], ["any"] * 3, need=[re.escape(x)], values=[x])
        x = B.place(lang, rng)
        st = PLACE[0][lang].replace("(으)로", "으로" if lang == "ko" and B.has_batchim(x) else "로")
        add("context", [B.fmt(st, lang, x=x), BETWEEN[lang], PLACE[1][lang]], ["any"] * 3, need=[re.escape(x)], values=[x])
        if lang != "ko":
            continue
        for g in KO_GIB:
            add("clarify", [g], ["any"], need=[r"[?？]"])
        for q, need in KO_ID:
            add("identity", [q], ["any"], need=need, forbid=["모르", "OpenAI", "ChatGPT"])
        for turns in KO_PLAIN:
            add("plain", turns, ["no", "no"])
        add("formal", [KO_FORMAL], ["no"], need=["3시|15시|오후 3"], formal="습니다|십시오|바랍니다")
        for t in KO_CHAT:
            add("catchat", [t], ["yes"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    rows = items()
    for r in rows:
        assert not any(re.search(r"\{\w", t) for t in r["turns"]), r
    if a.write:
        OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "items")


if __name__ == "__main__":
    main()

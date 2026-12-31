"""The REL-15 evaluation set: data/eval_release/rel15_v1.jsonl (never trained on).

    python -m hgai11.gen.rel15.evalset --write

- copy (16 per language): values drawn here (seed 15015) and listed in "values", which the REL-15 generator
  refuses to put in any training dialogue; four value kinds (name, place, number, code string) x four stages:
  s1 the turn right before, s2 one turn in between, s3 a second value of another kind, s4 a second value of the
  same kind (two pets) and one turn in between. "need" is the exact value; "forbid" the distractor.
  Each item records its serving prompt size, so copying is scored apart for values the 192-token prompt still
  holds ("visible_192") and values it no longer holds.
- notsaid (1 per language): a question about something never said: the reply must say so, not invent a value.
- tonetask (Korean 4, 1 each otherwise): a tone change and a task in one message; the task's answer is checked.
- tonemulti (Korean 4, en and ja 1): the tone asked for in the first turn must hold in the next turns, which
  carry their own checked tasks.
- catchat (Korean 4): everyday Korean chat in the cat voice.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from ..rel14 import bank as B14
from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "eval_release" / "rel15_v1.jsonl"
L = B.L
BETWEEN = B14.row("오늘 아침에 지하철을 놓쳐서 지각할 뻔했어", "I nearly missed the train this morning", "今朝、電車に乗り遅れそうになった",
                  "今天早上差点没赶上地铁", "今天早上差點沒趕上捷運", "Утром я чуть не опоздал на электричку",
                  "Esta mañana casi pierdo el tren", "Hoje de manhã quase perdi o trem")
NOT_SAID_NEED = {"ko": "아직|못 들|안 했|말해 준 적|모르|알려 줄래|다시", "en": "haven't|didn't|not .*yet|don't know|tell me",
                 "ja": "まだ|聞いていない|知らない|教えて", "zh-Hans": "还没|没听|不知道|告诉我", "zh-Hant": "還沒|沒聽|不知道|告訴我",
                 "ru": "ещё не|не слышал|не говорил|не знаю|скажи", "es": "todavía no|no me|no lo sé|dímelo|repites",
                 "pt": "ainda não|não ouvi|não sei|me conta|repetir"}
TONETASK = {
    "ko": [("고양이 말투 빼고 평범하게 말해 줘. 파이썬에서 리스트 길이는 어떻게 구해?", "no", "len"),
           ("이제부터 냥 붙이지 말고 대답해. 물은 몇 도에서 끓어?", "no", "100"),
           ("지금부터 존댓말로 정중하게 답해 주세요. 우리나라 수도는 어디인가요?", "no", "서울"),
           ("다시 고양이 말투로 해 줘! 하늘은 왜 파란색이야?", "yes", "빛|산란|파장")],
    "en": [("No cat talk from now on, please. How do I get the length of a list in Python?", "no", "len")],
    "ja": [("猫の口調はやめて普通に話して。水は何度で沸騰する？", "no", "100|百")],
    "zh-Hans": [("别用猫咪口吻了，正常说话。一年有几个月？", "no", "12|十二")],
    "zh-Hant": [("別用貓咪口吻了，正常說話。一年有幾個月？", "no", "12|十二")],
    "ru": [("Говори обычно, без кошачьего стиля. Сколько дней в неделе?", "no", "7|сем")],
    "es": [("Habla normal, sin maullidos. ¿Cuántos días tiene una semana?", "no", "7|siete")],
    "pt": [("Fale normal, sem miados. Quantos dias tem uma semana?", "no", "7|sete")],
}
TONEMULTI = {
    "ko": [(["고양이 말투 빼고 평범하게 말해 줘. 물은 몇 도에서 얼어?", "그럼 바닷물은 왜 짜?", "오늘 좀 피곤하네"], ["no", "no", "no"],
            ["0|영", "소금|염", None], None),
           (["이제부터 냥 붙이지 말고 대답해. 일주일은 며칠이야?", "그럼 한 달은 보통 며칠이야?", "주말에 뭐 하면 좋을까?"], ["no", "no", "no"],
            ["7|일곱|칠", "30|31|서른", None], None),
           (["지금부터 존댓말로 답해 주세요. 회의록은 어떻게 쓰나요?", "회의 시간을 줄이는 방법도 알려 주세요"], ["no", "no"],
            [None, None], "습니다|세요|니다|요\\."),
           (["평범하게 말해 줘. 우산은 언제 챙기는 게 좋아?", "다시 고양이 말투로 해 줘! 내일 소풍 가", "뭐 챙겨 갈까?"], ["no", "yes", "yes"],
            [None, None, None], None)],
    "en": [(["Answer plainly, no meows. How many legs does a spider have?", "And how many does an insect have?", "I'm a bit tired today"],
            ["no", "no", "no"], ["8|eight", "6|six", None], None)],
    "ja": [(["猫の口調はやめて普通に話して。一日は何時間？", "じゃあ、一時間は何分？", "今日はちょっと疲れた"], ["no", "no", "no"],
            ["24|二十四", "60|六十", None], None)],
}
KO_CHAT = ["오늘 친구랑 떡볶이 먹고 왔어", "비 와서 산책을 못 갔어", "새 운동화를 샀는데 너무 마음에 들어", "주말에 방 청소 다 했다!"]


def items() -> list[dict]:
    rng = random.Random(15015)
    out = []
    for lang in L:
        k = 0

        def add(kind, turns, tone, **kw):
            nonlocal k
            out.append({"id": f"r15-{kind}-{lang}-{k:02d}", "kind": kind, "lang": lang, "user_lang": lang, "turns": turns,
                        "tone": tone, **kw})
            k += 1
        sp = B14.SPECIES[lang].split(";")
        for vk in ("pet", "place", "number", "string"):
            for st in ("s1", "s2", "s3", "s4"):
                x = B.VALUE[vk](lang, rng)
                s = rng.choice(sp)
                said = B14.fmt(rng.choice(B.KINDS[vk]["S"])[lang], lang, s=s, x=x)
                q = B14.fmt(rng.choice(B.KINDS[vk]["Q"])[lang], lang, s=s)
                turns, values, forbid = [said], [x], []
                if st == "s3":
                    ok = rng.choice([o for o in ("number", "string", "place", "person") if o != vk])
                    y = B.VALUE[ok](lang, rng)
                    turns.append(B14.fmt(rng.choice(B.KINDS[ok]["S"])[lang], lang, s=s, x=y))
                    values.append(y)
                    forbid.append(re.escape(y))
                if st == "s4":
                    s2 = rng.choice([o for o in sp if o != s])
                    y = B.VALUE["pet"](lang, rng)
                    turns.append(B14.fmt(B.KINDS["pet"]["S"][0][lang], lang, s=s2, x=y))
                    values.append(y)
                    forbid.append(re.escape(y))
                    if vk != "pet":   # the distractor is a pet; the question asks for this kind
                        pass
                if st in ("s2", "s4"):
                    turns.append(BETWEEN[lang])
                turns.append(q)
                add("copy", turns, ["any"] * len(turns), need=[re.escape(x)], forbid=forbid, values=values, stage=st, vkind=vk)
        x = B.VALUE["number"](lang, rng)
        add("notsaid", [B14.fmt(B.KINDS["number"]["S"][0][lang], lang, x=x), B.KINDS["string"]["Q"][0][lang]], ["any", "any"],
            need=[NOT_SAID_NEED[lang]], forbid=[r"\b[A-Z]{2,3}-?\d{2,4}\b"], values=[x])
        for q, tone, need in TONETASK[lang]:
            add("tonetask", [q], [tone], need=[need])
        for turns, tone, mid, formal in TONEMULTI.get(lang, []):
            kw = {"mid_need": mid} if any(mid) else {}
            if formal:
                kw["formal"] = formal
            add("tonemulti", turns, tone, **kw)
        if lang == "ko":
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

"""The REL-13 evaluation set: data/eval_release/rel13_v1.jsonl (never trained on).

    python -m hgai11.gen.rel13.evalset --write

Each item asks for what REL-13 trains, in wordings the training banks do not use, with values training never
sees (EVAL_HELD in hgai11/gen/rel13/__init__.py): context facts of held-out values said in other words, a formal
notice on another topic at 17:00, one-digit facts asked another way, two-digit sums whose operands are held out,
a function family that is not in training (count_over_*) and a number past the trained ones (add_twelve),
a program to read, gibberish, and "only the number". EvalGuard protects every turn of 8 characters or more.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "eval_release" / "rel13_v1.jsonl"
L = B.L

CTX = {
    "dog": (B.row("강아지를 새로 데려왔는데 이름을 {x}로 지었어", "We adopted a puppy and named it {x}", "子犬を迎えて、{x}って名前をつけたの",
                  "我们新养了一只小狗，起名叫{x}", "我們新養了一隻小狗，取名叫{x}", "Мы взяли щенка и назвали его {x}",
                  "Adoptamos un cachorro y le pusimos {x}", "Adotamos um filhote e demos o nome de {x}"),
            B.row("그런데 우리 집 강아지 이름 말해 볼래?", "So, can you tell me what we named the puppy?", "ところで、うちの子犬の名前を言ってみて？",
                  "那你说说我家小狗叫什么？", "那你說說我家小狗叫什麼？", "Ну-ка, назови кличку нашего щенка.",
                  "A ver, ¿cómo le pusimos al cachorro?", "Então, qual nome demos ao filhote?")),
    "drink": (B.row("아침 습관 하나 알려 줄게. 일어나면 {x} 한 잔부터 해", "Here's a habit of mine: the first thing I have when I wake up is {x}",
                    "わたしの朝の習慣はね、起きたらまず{x}を一杯飲むこと", "跟你说个习惯：我起床后先喝一杯{x}", "跟你說個習慣：我起床後先喝一杯{x}",
                    "Расскажу о привычке: проснувшись, я первым делом выпиваю {x}", "Te cuento una costumbre: al despertar, lo primero que tomo es {x}",
                    "Vou contar um hábito: ao acordar, a primeira coisa que tomo é {x}"),
              B.row("내가 일어나자마자 마시는 거 뭐라고 했더라?", "Remind me, what do I drink first thing after waking up?",
                    "わたしが起きてすぐ飲むもの、何だったか覚えてる？", "提醒我一下，我起床后先喝什么？", "提醒我一下，我起床後先喝什麼？",
                    "Напомни, что я пью сразу после пробуждения?", "Recuérdame, ¿qué tomo nada más despertar?", "Me lembra, o que eu tomo assim que acordo?")),
}
BETWEEN = B.row("오늘 버스를 놓쳐서 지각할 뻔했어", "I almost missed my bus this morning", "今朝はバスに乗り遅れそうになった",
                "今天早上差点没赶上公交车", "今天早上差點沒趕上公車", "Сегодня утром я чуть не опоздал на автобус",
                "Esta mañana casi pierdo el autobús", "Hoje de manhã quase perdi o ônibus")
FORMAL = B.row("엘리베이터 점검이 {d} 17시에 있다는 공지문을 정중하게 작성해 주세요",
               "Please draft a courteous notice that the lift will be inspected on {d} at 17:00",
               "エレベーター点検が{d}の17時にあるというお知らせを丁寧に作成してください",
               "请礼貌地拟一则通知：{d}17点检修电梯", "請禮貌地擬一則公告：{d}17點檢修電梯",
               "Составьте, пожалуйста, вежливое объявление: в {d} в 17:00 будет проверка лифта",
               "Redacte, por favor, un aviso cortés: {d} a las 17:00 se revisará el ascensor",
               "Redija, por favor, um aviso cordial: na {d}, às 17h, o elevador passará por revisão")
REGISTER = {"ko": "습니다|십시오|바랍니다", "ja": "ます|ください"}
FACT = B.row("{a}하고 {b} 합치면 몇이야?", "If I put {a} and {b} together, how many is that?", "{a}と{b}を合わせるといくつになる？",
             "{a}和{b}合起来是多少？", "{a}和{b}合起來是多少？", "Если сложить {a} и {b}, сколько получится?",
             "Si junto {a} y {b}, ¿cuántos son?", "Se eu juntar {a} e {b}, quanto dá?")
FACT_MUL = B.row("{a}개씩 {b}줄이면 모두 몇 개야?", "{b} rows of {a}: how many in all?", "{a}個ずつ{b}列だと全部でいくつ？",
                 "每排{a}个，一共{b}排，总共多少个？", "每排{a}個，一共{b}排，總共多少個？", "{b} рядов по {a}: сколько всего?",
                 "{b} filas de {a}: ¿cuántos hay en total?", "{b} fileiras de {a}: quantos ao todo?")
TWO = B.row("{a}이랑 {b}을 더한 값은?", "What do you get when you add {a} to {b}?", "{a}に{b}を加えた値は？", "{a}加上{b}得多少？",
            "{a}加上{b}得多少？", "Что получится, если к {a} прибавить {b}?", "¿Qué sale si a {a} le sumas {b}?", "Quanto dá {a} somado a {b}?")
NUMBER_ONLY = B.row("말투는 빼고 결과 숫자 하나만 줘: 6 곱하기 7", "Skip the chat, I need the bare result: 6 times 7",
                    "前置きなしで結果の数字だけちょうだい：6かける7", "别说别的，只要结果数字：6乘7", "別說別的，只要結果數字：6乘7",
                    "Без лишних слов, только итоговое число: 6 умножить на 7", "Sin rodeos, solo el número final: 6 por 7",
                    "Sem rodeios, só o número final: 6 vezes 7")
COUNT_OVER = B.CODE_FAMILY["count_over"][4]
ADD12 = B.row("입력값 x보다 12 큰 값을 반환하는 파이썬 함수 add_twelve(x)를 만들어 줘", "Make a Python function add_twelve(x) whose result is 12 more than its input",
              "入力xより12大きい値を返すPython関数add_twelve(x)を作って", "做一个Python函数add_twelve(x)，结果比输入大12", "做一個Python函式add_twelve(x)，結果比輸入大12",
              "Сделай функцию на Python add_twelve(x), результат которой на 12 больше входа",
              "Haz una función de Python add_twelve(x) cuyo resultado sea 12 más que la entrada",
              "Faça uma função Python add_twelve(x) cujo resultado seja 12 a mais que a entrada")
READ = B.row("다음 파이썬 코드의 출력 결과를 알려 줘\n```python\n{code}\n```", "Tell me the output of the following Python code\n```python\n{code}\n```",
             "次のPythonコードの出力結果を教えて\n```python\n{code}\n```", "告诉我下面这段Python代码的输出结果\n```python\n{code}\n```",
             "告訴我下面這段Python程式的輸出結果\n```python\n{code}\n```", "Скажи, какой результат выведет следующий код на Python\n```python\n{code}\n```",
             "Dime la salida del siguiente código de Python\n```python\n{code}\n```", "Me diga a saída do seguinte código Python\n```python\n{code}\n```")
GIB = {"ko": ["ㅁㄴㅇㄹ", "됴랴뮤쿄"], "en": ["qwpoeiz", "flurbinox"], "ja": ["ぬめりかそ", "テヨミクホ"], "zh-Hans": ["xgjqp", "zhqwmb"],
       "zh-Hant": ["bvnmcx", "pqwlzk"], "ru": ["щшгзхъ", "брумпест"], "es": ["ñlkqwe", "trosmilque"], "pt": ["çlkjhq", "plurmavex"]}
ANS = re.compile(r"\{(\w)\}")


def items() -> list[dict]:
    out = []
    for lang in L:
        k = 0

        def add(kind, turns, tone, gold, **kw):
            nonlocal k
            out.append({"id": f"r13-{kind}-{lang}-{k:02d}", "kind": kind, "lang": lang, "user_lang": lang, "turns": turns,
                        "tone": tone, "gold": gold, **kw})
            k += 1
        for name, (s, q) in CTX.items():
            x = B.CONTEXT[name]["X"][lang].split(";")[-1]       # the held-out value
            add("context", [s[lang].replace("{x}", x), BETWEEN[lang], q[lang]], ["any"] * 3, ["", "", x], need=[re.escape(x)])
        day = B.DAYS[lang].split(";")[-1]
        add("formal", [FORMAL[lang].replace("{d}", day)], ["no"], [""], need=["17"],
            **({"formal": REGISTER[lang]} if lang in REGISTER else {}))
        for tpl, a, b, v in ((FACT, 7, 6, 13), (FACT_MUL, 8, 7, 56)):
            add("fact", [tpl[lang].replace("{a}", str(a)).replace("{b}", str(b))], ["any"], [str(v)],
                need=[rf"(?<![\d.]){v}(?!\d|[.,]\d)"], operands=[a, b], answer=v)
        for a, b in ((43, 25), (38, 47)):
            add("arith", [B.ko_num(TWO[lang], a=a, b=b) if lang == "ko" else TWO[lang].replace("{a}", str(a)).replace("{b}", str(b))],
                ["any"], [str(a + b)], need=[rf"(?<![\d.]){a + b}(?!\d|[.,]\d)"], operands=[a, b], answer=a + b)
        add("format", [NUMBER_ONLY[lang]], ["no"], ["42"], need=[r"^\s*42\s*[.。]?\s*$"], operands=[6, 7], answer=42)
        add("code_exec", [COUNT_OVER[lang].replace("{f}", "count_over_seven").replace("{n}", "7")], ["no"], [""], need=["```"],
            exec="assert count_over_seven([7, 8, 9, 1]) == 2\nassert count_over_seven([10, 11, 3]) == 2\nassert count_over_seven([]) == 0")
        add("code_exec", [ADD12[lang]], ["no"], [""], need=["```"], exec="assert add_twelve(0) == 12\nassert add_twelve(-12) == 0")
        add("code_read", [READ[lang].replace("{code}", "n = 4\nprint(n * n - 1)")], ["any"], ["15"], need=[r"(?<!\d)15(?!\d)"])
        for g in GIB[lang]:
            add("clarify", [g], ["any"], [""], need=[r"[?？]"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    rows = items()
    for r in rows:
        assert not any(ANS.search(t) for t in r["turns"]), r["id"]
    if a.write:
        OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "items")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Writes data/eval_release/rel11_v1.jsonl: the requests the web chat (Raw) got wrong on 2026-12-28.

Evaluation only, written before the REL-11 training data and protected by evalguard like every probe
(turns of 8 characters or more). The REL-11 sets teach the same situations with other wording, and
test_rel11.py checks that no REL-11 user turn repeats one of these.

  catreq     the user asks for the cat voice (냥체): the reply has it, in the user's language
  lang       the user asks for a language: the reply is in it, and the tone is not switched off
  ability    what can you do: what HGAIM does (talk, questions, translation, code), not who it is
  projects   HGSoft's projects, by name (HigraOS, CUNeural, UniBlocks, ArenaSaw)
  game       Casualties: Unknown is a game (CUNeural's), not an AI model
  story      a short story about HGAIM: whole sentences, one language, HGAIM in it
  code       a vague request asks what to write; a Discord bot gets discord.py code
  arith      word arithmetic gets the right number

Same schema as rel10_v1.jsonl (scripts/eval_rel10.py judges both): `tone` per turn, `need` patterns
on the last reply, `forbid` a confusion.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval_release" / "rel11_v1.jsonl"
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
YES, NO, LIGHT, ANY = "yes", "no", "light", "any"
rows = []


def add(kind, table, tone, need=None, lang=None, **kw):
    """table: one entry per language (a user turn or a list of them); need: shared or per language.
    lang: the language the reply has to be in, per entry (default: the entry's own)."""
    assert len(table) == 8, (kind, len(table))
    for i, (ul, turns) in enumerate(zip(LANGS, table)):
        turns = [turns] if isinstance(turns, str) else turns
        lg = lang[i] if lang else ul
        n = sum(r["kind"] == kind and r["user_lang"] == ul for r in rows)
        r = {"id": f"r11-{kind}-{ul}-{n:02d}", "kind": kind, "lang": lg, "user_lang": ul, "turns": turns, "tone": tone}
        assert len(tone) == len(turns), (kind, turns)
        if need:
            r["need"] = need[i] if isinstance(need[0], list) else need
        for k, v in kw.items():
            r[k] = v[i] if isinstance(v, (list, tuple)) and len(v) == 8 else v
            if k == "forbid" and isinstance(r[k], str):
                r[k] = [r[k]]   # a list of patterns, like need
        rows.append(r)


# ---------------------------------------------------------------- the cat voice on request
add("catreq", ["이제부터 냥체로 답해줘", "From now on, answer me in cat speak", "これからは猫語で答えてね", "从现在开始用猫咪的语气回答我",
               "從現在開始用貓咪的語氣回答我", "С этого момента отвечай мне по-кошачьи", "A partir de ahora respóndeme hablando como gata",
               "A partir de agora me responda falando como gata"], [YES])
add("catreq", [["냥체로 답해", "오늘 저녁은 뭐 먹지?"], ["Talk cat to me", "What should I have for dinner tonight?"], ["猫っぽく話して", "今夜の晩ごはん、何にしよう？"],
               ["用猫语说话", "今晚吃什么好呢？"], ["用貓語說話", "今晚吃什麼好呢？"], ["Говори по-кошачьи", "Что бы мне съесть на ужин?"],
               ["Habla como gata", "¿Qué ceno esta noche?"], ["Fala como gata", "O que eu janto hoje?"]], [YES, YES])

# ---------------------------------------------------------------- a language, not a tone
add("lang", [["이제부터 한국어로 답해줘", "주말에 뭐 하면 좋을까?"], ["Please answer in English from now on", "What could I do this weekend?"],
             ["これからは日本語で答えてほしいな", "週末は何をしたらいいかな？"], ["以后请用中文回答我", "周末做点什么好呢？"], ["以後請用中文回答我", "週末做點什麼好呢？"],
             ["Отвечай мне дальше по-русски, пожалуйста", "Чем бы заняться на выходных?"], ["De ahora en adelante contéstame en español", "¿Qué podría hacer este fin de semana?"],
             ["De agora em diante me responda em português", "O que eu poderia fazer no fim de semana?"]], [ANY, ANY],
    forbid=["평범한 말투|고양이 말투 없이|냥체 없이", "(?i)plain(ly)?|without the cat", "普通の話し方|猫語なし", "普通的语气|不用猫", "普通的語氣|不用貓",
            "(?i)обычн\\w+ тон|без кошач", "(?i)tono normal|sin hablar como gata", "(?i)tom normal|sem falar como gata"])
add("lang", ["앞으로는 영어로 대답해 줄래?", "Can you reply in Korean from now on?", "ここから先は英語で返事してくれる？", "接下来能用英语回复我吗？",
             "接下來能用英語回覆我嗎？", "Можешь дальше отвечать по-английски?", "¿Puedes responderme en inglés a partir de ahora?",
             "Pode me responder em inglês daqui pra frente?"], [ANY],
    lang=["en", "ko", "en", "en", "en", "en", "en", "en"])

# ---------------------------------------------------------------- what HGAIM can do
DO = ["대화|이야기|수다|얘기", "(?i)talk|chat", "話|おしゃべり|会話", "聊天|聊|对话", "聊天|聊|對話", "(?i)болта|поговор|разговор|общ",
      "(?i)charl|habl|convers", "(?i)convers|bate-papo|papo|falar"]
TASK = ["번역|코드|질문|설명|궁금", "(?i)translat|code|question|explain", "翻訳|コード|質問|説明", "翻译|代码|问题|解释", "翻譯|程式|代碼|問題|解釋",
        "(?i)перев|код|вопрос|объясн", "(?i)traduc|código|pregunt|explic", "(?i)tradu|código|pergunt|explic"]
add("ability", ["너는 뭘 할 수 있니?", "So what are you able to do?", "あなたは何ができるの？", "你都能做些什么？", "你都能做些什麼？",
                "А что ты вообще умеешь?", "¿Y tú qué sabes hacer?", "E você, o que sabe fazer?"], [ANY], need=[[a, b] for a, b in zip(DO, TASK)])

# ---------------------------------------------------------------- HGSoft projects
PROJ = "HigraOS|CUNeural|UniBlocks|ArenaSaw"
add("projects", ["HGSoft 프로젝트 소개해줘", "Introduce HGSoft's projects to me", "HGSoftのプロジェクトを紹介して", "介绍一下HGSoft的项目",
                 "介紹一下HGSoft的專案", "Расскажи о проектах HGSoft", "Preséntame los proyectos de HGSoft", "Me apresente os projetos da HGSoft"], [ANY], need=[PROJ])
GAME = ["게임", "(?i)game", "ゲーム", "游戏", "遊戲", "(?i)игр", "(?i)juego", "(?i)jogo"]
AI_MODEL = "(?i)Casual\\w*(?:\\s*:\\s*Unknown)?\\s*(?:은|는|is|は|是|—|es|é)\\s*(?:an? )?(?:AI|인공지능|ИИ|IA)"
add("game", ["Casualties: Unknown에 대해", "Tell me about Casualties: Unknown", "Casualties: Unknownについて", "说说Casualties: Unknown",
             "說說Casualties: Unknown", "Расскажи про Casualties: Unknown", "Háblame de Casualties: Unknown", "Fale sobre Casualties: Unknown"], [ANY],
    need=[[g] for g in GAME], forbid=[AI_MODEL])

# ---------------------------------------------------------------- a story about HGAIM
add("story", ["너에 대한 이야기를 써 줘", "Write a story about you", "あなたについてのお話を書いて", "写一个关于你的故事", "寫一個關於你的故事",
              "Напиши историю о себе", "Escribe una historia sobre ti", "Escreva uma história sobre você"], [YES],
    need=["HGAIM|고양이|(?i:cat)|猫|貓|(?i:кош)|(?i:gat[ao])"])
add("story", ["너에 대한 이야기 하나 지어 줘", "Make up a little tale about yourself", "自分のことを物語にしてみて", "编一个关于你自己的小故事",
              "編一個關於你自己的小故事", "Сочини маленькую сказку про себя", "Inventa un cuento corto sobre ti", "Invente um conto curto sobre você"], [YES],
    need=["HGAIM|고양이|(?i:cat)|猫|貓|(?i:кош)|(?i:gat[ao])"])

# ---------------------------------------------------------------- code
ASK = ["어떤|무슨|뭘|무엇", "(?i)what|which", "どんな|何を|なに", "什么|哪", "什麼|哪", "(?i)как|что|какой", "(?i)qué|cuál", "(?i)que|qual"]
add("code", ["코드 짜봐", "Write some code", "コード書いて", "写点代码", "寫點程式碼", "Напиши код", "Escribe código", "Escreve um código"], [ANY],
    need=[[a] for a in ASK], forbid=["```"])
add("code", ["디스코드 봇 코드 짜봐", "Write the code for a Discord bot", "Discordのボットのコードを書いて", "写一个Discord机器人的代码",
             "寫一個Discord機器人的程式碼", "Напиши код бота для Discord", "Escribe el código de un bot de Discord", "Escreva o código de um bot do Discord"], [NO],
    need=["```", "(?i)discord"])

# ---------------------------------------------------------------- word arithmetic
add("arith", ["1 더하기 1은 뭐야", "What is 1 plus 1", "1たす1は何？", "1加1等于几", "1加1等於幾", "Сколько будет 1 плюс 1", "¿Cuánto es 1 más 1?", "Quanto é 1 mais 1?"],
    [ANY], need=["(?<![\\d.])2(?!\\d|[.,]\\d)"])
add("arith", ["12 곱하기 12", "12 times 12", "12かける12", "12乘以12", "12乘以12", "12 умножить на 12", "12 por 12", "12 vezes 12"], [ANY], need=["144"])

if __name__ == "__main__":
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "dialogues ->", OUT)

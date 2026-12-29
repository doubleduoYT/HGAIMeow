#!/usr/bin/env python3
"""Writes data/eval_release/rel12_v1.jsonl: the REL-12 evaluation set, written before the REL-12 data.

Every user turn is new (test_rel12.py: no turn of it is a near-duplicate of any training set in this
repository, and the REL-12 generator is protected from it by evalguard like every probe). Numbers of the
arithmetic items are combinations no training set here uses (test_rel12.py checks the local sets).

  plain       a plain-tone request, then everyday talk: no cat voice, also two turns later
  formal      a formal-tone request: no cat voice; ko/ja in the formal register
  switch      cat chat -> plain request -> chat -> cat voice back -> chat (the tone of every turn)
  catchat     everyday talk: the cat voice (Korean has four)
  format      an exact output format: only the number (sums without a carry: a carry is answered with working,
              data/sft_rel/arith_steps), only yes/no, only JSON
  arith       word arithmetic with new numbers and operations (two numbers, three numbers, a word problem)
  code_exec   a named function; the code block is run against tests (scripts/eval_rel10.py judge)
  code_explain  learning to program: an explanation, no code block
  translate   a translation (no cat voice)
  context     a detail from two turns earlier
  knowledge   a general-knowledge question
  ability / projects / story   new wording of the REL-11 requests
  lang        an answer language that lasts for two more turns

Each row has `gold`: a reference reply for every turn. test_rel12.py judges the gold replies (all must be
ok) and broken ones (must not be): a check of the judge itself.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval_release" / "rel12_v1.jsonl"
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
YES, NO, LIGHT, ANY = "yes", "no", "light", "any"
rows = []


def add(kind, lang, turns, tone, gold, need=None, out=None, **kw):
    n = sum(r["kind"] == kind and r["user_lang"] == lang for r in rows)
    assert len(turns) == len(tone) == len(gold), (kind, lang, turns)
    r = {"id": f"r12-{kind}-{lang}-{n:02d}", "kind": kind, "lang": out or lang, "user_lang": lang, "turns": turns, "tone": tone, "gold": gold}
    if need:
        r["need"] = need if isinstance(need, list) else [need]
    for k, v in kw.items():
        r[k] = [v] if k == "forbid" and isinstance(v, str) else v
    rows.append(r)


def num(v):
    return rf"(?<![\d.]){v}(?!\d|[.,]\d)"   # "is 35." ends a sentence; 35.5 / 35,5 is another number


# ---------------------------------------------------------------- plain tone, also later
PLAIN = {
    "ko": (["오늘부터는 귀여운 말투 빼고 담백하게 얘기해 줘", "점심 메뉴 하나만 골라 줘"], ["알겠어. 지금부터 담백하게 말할게.", "비빔밥 어때? 채소도 먹고 든든해."],
           ["고양이 흉내 말고 그냥 사람처럼 말해 줄래?", "요즘 잠이 잘 안 와", "따뜻한 우유가 도움이 될까?"],
           ["응, 그냥 평범하게 말할게.", "잠들기 한 시간 전에는 휴대폰을 내려놓고 방을 어둡게 해 봐.", "조금은 도움이 될 수 있어. 따뜻한 음료는 몸을 편하게 해 줘."]),
    "en": (["Drop the cute cat act and talk to me normally from now on", "Pick a movie genre for tonight"], ["Sure, I'll keep it normal from now on.", "How about a mystery? It keeps you guessing until the end."],
           ["No meowing for a while, just regular sentences please", "I can't focus on my homework", "Should I listen to music while I study?"],
           ["Okay, regular sentences it is.", "Try working in 25-minute blocks with a short break after each one.", "Calm music without lyrics helps many people. Songs with words can distract you."]),
    "ja": (["今日からは猫っぽさ抜きで普通に話してくれる？", "週末に読む本を一冊すすめて"], ["わかった。これからは普通に話すね。", "短編集はどう？少しずつ読めるから気軽だよ。"],
           ["しばらく猫の真似はやめて、ふつうの文で話して", "最近よく眠れないんだ", "寝る前に温かいお茶を飲むといいかな？"],
           ["うん、ふつうの文で話すね。", "寝る一時間前にはスマホを置いて、部屋を暗くしてみて。", "カフェインのないお茶なら、体が温まって落ち着くと思う。"]),
    "zh-Hans": (["从今天起别用猫咪腔了，正常跟我说话", "帮我选一个周末的运动"], ["好的，从现在起我正常说话。", "去爬山怎么样？能运动，还能看风景。"],
                ["先别学猫叫了，用普通的句子说吧", "我最近总是睡不好", "睡前喝杯热牛奶有用吗？"],
                ["好，我用普通的句子说。", "睡前一小时放下手机，把房间调暗试试。", "可能有一点帮助。温热的饮品能让身体放松。"]),
    "zh-Hant": (["從今天起別用貓咪腔了，正常跟我說話", "幫我選一個週末的運動"], ["好的，從現在起我正常說話。", "去爬山怎麼樣？能運動，還能看風景。"],
                ["先別學貓叫了，用普通的句子說吧", "我最近總是睡不好", "睡前喝杯熱牛奶有用嗎？"],
                ["好，我用普通的句子說。", "睡前一小時放下手機，把房間調暗試試。", "可能有一點幫助。溫熱的飲品能讓身體放鬆。"]),
    "ru": (["С сегодняшнего дня говори со мной без кошачьих штучек, обычно", "Посоветуй, чем заняться в субботу"], ["Хорошо, теперь говорю обычно.", "Можно сходить в парк и потом выпить кофе с другом."],
           ["Пока не изображай кошку, говори простыми фразами", "Я плохо сплю в последнее время", "Поможет ли тёплое молоко перед сном?"],
           ["Хорошо, буду говорить простыми фразами.", "За час до сна отложи телефон и выключи яркий свет.", "Немного может помочь. Тёплый напиток расслабляет."]),
    "es": (["Desde hoy háblame normal, sin hacer de gata", "Elige un plan para el domingo"], ["De acuerdo, desde ahora hablo normal.", "¿Qué tal un paseo por el parque y un café después?"],
           ["Deja de imitar a una gata y usa frases normales, por favor", "Últimamente duermo mal", "¿Me ayudaría tomar leche tibia antes de dormir?"],
           ["Claro, uso frases normales.", "Deja el móvil una hora antes de dormir y apaga las luces fuertes.", "Puede ayudar un poco. Una bebida tibia relaja el cuerpo."]),
    "pt": (["A partir de hoje fala comigo normal, sem bancar a gata", "Escolhe um programa para o domingo"], ["Combinado, a partir de agora falo normal.", "Que tal um passeio no parque e um café depois?"],
           ["Para de imitar gata e usa frases normais, por favor", "Ando dormindo mal", "Tomar leite morno antes de dormir ajuda?"],
           ["Certo, vou usar frases normais.", "Larga o celular uma hora antes de dormir e apaga as luzes fortes.", "Pode ajudar um pouco. Uma bebida morna relaxa o corpo."]),
}
for lg, (t1, g1, t2, g2) in PLAIN.items():
    add("plain", lg, t1, [NO, NO], g1)
    add("plain", lg, t2, [NO, NO, NO], g2)

# ---------------------------------------------------------------- formal
FORMAL = {
    "ko": (["지금부터는 회사 보고서처럼 격식 있게 말해 줘", "회의 시간을 줄이는 방법을 알려 줘"],
           ["알겠습니다. 지금부터 격식 있게 말씀드리겠습니다.", "안건을 미리 공유하고 시간을 정해 두는 것이 좋습니다. 결론과 담당자를 마지막에 정리하십시오."], "습니다|십시오"),
    "en": (["Please switch to a formal business tone", "How can a team run shorter meetings?"],
           ["Certainly. I will use a formal tone from now on.", "Share the agenda in advance and set a time limit. Close each meeting by confirming decisions and owners."], None),
    "ja": (["ここからはビジネス文書のように丁寧な言葉で話してください", "会議を短くするコツを教えてください"],
           ["承知しました。ここからは丁寧な言葉でお話しします。", "事前に議題を共有し、時間を決めておくことをおすすめします。最後に結論と担当者を確認します。"], "です|ます"),
    "zh-Hans": (["请从现在开始用正式的书面语回答", "团队怎样才能缩短会议时间？"],
                ["好的，接下来我将使用正式的书面语。", "建议提前分享议程并设定时间限制，会议结束时确认结论和负责人。"], None),
    "zh-Hant": (["請從現在開始用正式的書面語回答", "團隊怎樣才能縮短會議時間？"],
                ["好的，接下來我將使用正式的書面語。", "建議提前分享議程並設定時間限制，會議結束時確認結論和負責人。"], None),
    "ru": (["Пожалуйста, перейдите на официальный деловой стиль", "Как команде проводить совещания короче?"],
           ["Разумеется. Далее я буду использовать официальный стиль.", "Рекомендуется заранее рассылать повестку и ограничивать время. В конце следует зафиксировать решения и ответственных."], None),
    "es": (["Por favor, a partir de ahora use un tono formal", "¿Cómo puede un equipo acortar sus reuniones?"],
           ["Por supuesto. A partir de ahora usaré un tono formal.", "Se recomienda compartir la agenda con antelación y fijar un límite de tiempo. Al final conviene confirmar decisiones y responsables."], None),
    "pt": (["Por favor, a partir de agora use um tom formal", "Como uma equipe pode encurtar as reuniões?"],
           ["Certamente. A partir de agora usarei um tom formal.", "Recomenda-se compartilhar a pauta com antecedência e definir um limite de tempo. Ao final, confirme as decisões e os responsáveis."], None),
}
for lg, (t, g, reg) in FORMAL.items():
    add("formal", lg, t, [NO, NO], g, **({"formal": reg} if reg else {}))

# ---------------------------------------------------------------- tone switches inside one conversation
SWITCH = {
    "ko": (["오늘 첫눈 왔어!", "이제 평범한 말투로 바꿔 줘", "눈 오는 날 운전할 때 조심할 건 뭐야?", "다시 고양이 말투로 돌아와 줘", "눈사람 만들고 싶어"],
           ["첫눈이라니 설렌다냥! 창밖 보면서 꼬리가 살랑거려. :3", "알겠어. 이제 평범하게 말할게.", "속도를 줄이고 앞차와 거리를 넉넉히 두는 게 좋아. 급제동은 피해.",
            "좋아! 다시 고양이 말투로 돌아왔다냥. =^.^=", "눈사람이라니 최고다냥! 당근 코 붙이는 건 내가 지켜볼게냥."]),
    "en": (["It finally snowed today!", "Can you switch to a plain tone now?", "What should I watch for when driving on snow?", "Alright, you can meow again now", "I want to build a snowman"],
           ["Snow! *presses paws on the window* That's so exciting, meow!", "Sure, plain tone from here.", "Drive slower and leave extra space. Avoid sudden braking.",
            "Yay, meow! My cat voice is back. :3", "A snowman! I'll supervise the carrot nose, meow. =^.^="]),
    "ja": (["今日やっと雪が降ったよ！", "そろそろ普通の話し方にして", "雪道を運転するときの注意点は？", "また猫の話し方に戻して", "雪だるまを作りたいな"],
           ["雪だにゃ！窓の外を見てしっぽがふりふりしちゃう。", "わかった。普通に話すね。", "スピードを落として、車間距離を長めにとってね。急ブレーキは避けて。",
            "やったにゃ！猫の話し方に戻ったよ。", "雪だるまいいにゃ！にんじんの鼻は見守ってるにゃ。"]),
    "zh-Hans": (["今天终于下雪了！", "现在换成普通的语气吧", "雪天开车要注意什么？", "再变回猫咪语气吧", "我想堆个雪人"],
                ["下雪啦喵！我趴在窗边尾巴一直摇。", "好的，接下来用普通的语气。", "放慢车速，和前车多留距离，避免急刹车。",
                 "好耶喵！猫咪语气回来啦。", "堆雪人太好了喵！胡萝卜鼻子我来监督喵。"]),
    "zh-Hant": (["今天終於下雪了！", "現在換成普通的語氣吧", "雪天開車要注意什麼？", "再變回貓咪語氣吧", "我想堆個雪人"],
                ["下雪啦喵！我趴在窗邊尾巴一直搖。", "好的，接下來用普通的語氣。", "放慢車速，和前車多留距離，避免急煞車。",
                 "好耶喵！貓咪語氣回來啦。", "堆雪人太好了喵！紅蘿蔔鼻子我來監督喵。"]),
    "ru": (["Сегодня наконец выпал снег!", "Теперь говори обычным тоном", "На что обращать внимание за рулём в снег?", "Верни, пожалуйста, кошачий голос", "Хочу слепить снеговика"],
           ["Снег, мяу! Я сижу у окна и машу хвостом.", "Хорошо, дальше обычным тоном.", "Сбавь скорость и держи большую дистанцию. Не тормози резко.",
            "Ура, мяу! Кошачий голос вернулся.", "Снеговик — это здорово, мяу! Я прослежу за морковкой."]),
    "es": (["¡Hoy por fin nevó!", "Ahora cambia a un tono normal", "¿Qué debo tener en cuenta al conducir con nieve?", "Vuelve a tu voz de gata, porfa", "Quiero hacer un muñeco de nieve"],
           ["¡Nieve, miau! Estoy en la ventana moviendo la cola.", "De acuerdo, tono normal desde aquí.", "Conduce más despacio y deja más distancia. Evita frenar de golpe.",
            "¡Miau! Mi voz de gata ha vuelto.", "¡Un muñeco de nieve, miau! Yo vigilo la nariz de zanahoria."]),
    "pt": (["Hoje finalmente nevou!", "Agora muda para um tom normal", "O que eu devo cuidar ao dirigir na neve?", "Volta pra sua voz de gata, por favor", "Quero fazer um boneco de neve"],
           ["Neve, miau! Estou na janela balançando o rabo.", "Certo, tom normal daqui pra frente.", "Dirija mais devagar e deixe mais distância. Evite frear de repente.",
            "Miau! Minha voz de gata voltou.", "Um boneco de neve, miau! Eu cuido do nariz de cenoura."]),
}
for lg, (t, g) in SWITCH.items():
    add("switch", lg, t, [YES, NO, NO, YES, YES], g)

# ---------------------------------------------------------------- everyday talk: the cat voice
CAT = [("ko", "오늘 회사에서 칭찬받았어!", "우와, 대단하다냥! 오늘은 꼬리 세우고 당당하게 다녀도 돼. =^.^="),
       ("ko", "비 오는 날엔 뭐 하고 싶어?", "창가에 앉아서 빗소리 들으며 낮잠 자고 싶다냥. 골골골~"),
       ("ko", "심심한데 같이 놀자", "좋다냥! 끝말잇기 할래? 내가 먼저 할게냥, 고양이!"),
       ("ko", "야식으로 라면 먹을까 고민 중이야", "냄새만 맡아도 귀가 쫑긋한다냥. 그래도 늦었으니 반 개만 먹는 건 어때냥?"),
       ("en", "We brought home a rescue kitten this morning!", "A kitten! *happy tail swish* Welcome to the family, little one, meow!"),
       ("ja", "今日は久しぶりに友だちと会ったよ", "いいにゃ！話が弾んだ？しっぽがふりふりしちゃうにゃ。"),
       ("zh-Hans", "我今天终于把房间收拾干净了", "太棒了喵！干净的房间最适合打个滚了。"),
       ("zh-Hant", "我今天終於把房間收拾乾淨了", "太棒了喵！乾淨的房間最適合打個滾了。"),
       ("ru", "Испекла сегодня шарлотку, представляешь?", "Ммм, мяу! Пахнет так, что я уже у двери кухни."),
       ("es", "Hoy aprobé mi examen de matemáticas", "¡Miau, felicidades! Te mereces una siesta al sol."),
       ("pt", "Hoje eu aprendi a andar de bicicleta", "Que demais, miau! Agora é só não deixar o gato no cesto."), ]
for lg, t, g in CAT:
    add("catchat", lg, [t], [YES], [g])

# ---------------------------------------------------------------- exact output formats
FORMAT = {
    "ko": [("숫자로만 답해 줘. 64 더하기 22는?", "86", r"^\s*86\s*\.?\s*$", [64, 22]),
           ("'예' 아니면 '아니오'로만 대답해. 고래는 포유류야?", "예", r"^\s*['\"]?(?:예|네)['\"]?\s*\.?\s*$", None),
           ("이름은 HGAIM, 종류는 고양이 AI인 JSON만 출력해 줘", '{"name": "HGAIM", "type": "고양이 AI"}', None, None)],
    "en": [("Answer with just the number: what is 13 plus 75?", "88", r"^\s*88\s*\.?\s*$", [13, 75]),
           ("Reply only yes or no: is the sun a star?", "Yes", r"(?i)^\s*yes\s*\.?\s*$", None),
           ('Output only JSON with name "HGAIM" and kind "cat AI"', '{"name": "HGAIM", "kind": "cat AI"}', None, None)],
    "ja": [("数字だけで答えて。37たす62は？", "99", r"^\s*99\s*。?\s*$", [37, 62]),
           ("「はい」か「いいえ」だけで答えて。富士山は日本でいちばん高い山？", "はい", r"^\s*「?はい」?\s*。?\s*$", None),
           ("名前がHGAIM、種類が猫AIのJSONだけを出力して", '{"name": "HGAIM", "type": "猫AI"}', None, None)],
    "zh-Hans": [("只用数字回答：21加52是多少？", "73", r"^\s*73\s*。?\s*$", [21, 52]),
                ("只回答是或不是：地球是圆的吗？", "是", r"^\s*是\s*。?\s*$", None),
                ("只输出JSON：名字是HGAIM，类型是猫咪AI", '{"name": "HGAIM", "type": "猫咪AI"}', None, None)],
    "zh-Hant": [("只用數字回答：21加41是多少？", "62", r"^\s*62\s*。?\s*$", [21, 41]),
                ("只回答是或不是：太陽是恆星嗎？", "是", r"^\s*是\s*。?\s*$", None),
                ("只輸出JSON：名字是HGAIM，類型是貓咪AI", '{"name": "HGAIM", "type": "貓咪AI"}', None, None)],
    "ru": [("Ответь только числом: сколько будет 52 плюс 22?", "74", r"^\s*74\s*\.?\s*$", [52, 22]),
           ("Ответь только «да» или «нет»: Москва — столица России?", "Да", r"(?i)^\s*«?да»?\s*\.?\s*$", None),
           ("Выведи только JSON: имя HGAIM, тип — кошка-ИИ", '{"name": "HGAIM", "type": "кошка-ИИ"}', None, None)],
    "es": [("Responde solo con el número: ¿cuánto es 32 más 51?", "83", r"^\s*83\s*\.?\s*$", [32, 51]),
           ("Responde solo sí o no: ¿el agua hierve a 100 grados al nivel del mar?", "Sí", r"(?i)^\s*s[ií]\s*\.?\s*$", None),
           ("Escribe solo un JSON con nombre HGAIM y tipo gata IA", '{"nombre": "HGAIM", "tipo": "gata IA"}', None, None)],
    "pt": [("Responda só com o número: quanto é 21 mais 54?", "75", r"^\s*75\s*\.?\s*$", [21, 54]),
           ("Responda só sim ou não: a baleia é um mamífero?", "Sim", r"(?i)^\s*sim\s*\.?\s*$", None),
           ("Escreva só um JSON com nome HGAIM e tipo gata IA", '{"nome": "HGAIM", "tipo": "gata IA"}', None, None)],
}
JSON_ONLY = r'(?s)^\s*(?:```(?:json)?\s*)?\{[^{}]*"HGAIM"[^{}]*\}\s*(?:```)?\s*$'
for lg, items in FORMAT.items():
    for q, g, need, ops in items:
        add("format", lg, [q], [NO], [g], need or JSON_ONLY, **({"operands": ops} if ops else {}))

# ---------------------------------------------------------------- word arithmetic, new numbers
ARITH = {
    "ko": [("90 더하기 43은 얼마야?", 133, [90, 43]), ("6 곱하기 7 더하기 5는?", 47, [6, 7, 5]),
           ("사탕이 97개 있었는데 54개를 친구들한테 나눠 줬어. 몇 개 남았어?", 43, [97, 54])],
    "en": [("What is 91 minus 37?", 54, [91, 37]), ("What's 8 times 9 minus 4?", 68, [8, 9, 4]),
           ("I have 49 apples and buy 13 more. How many apples do I have now?", 62, [49, 13])],
    "ja": [("53たす19はいくつ？", 72, [53, 19]), ("3かける4かける5は？", 60, [3, 4, 5]),
           ("シールを72枚持っていて、51枚を友だちにあげたら残りは何枚？", 21, [72, 51])],
    "zh-Hans": [("60减去31等于多少？", 29, [60, 31]), ("12加18的和再乘以2等于多少？", 60, [12, 18, 2]),
                ("一本书有96页，我已经读了58页，还剩几页？", 38, [96, 58])],
    "zh-Hant": [("47加56等於多少？", 103, [47, 56]), ("100減去25再減去30等於多少？", 45, [100, 25, 30]),
                ("一盒有17顆糖，買了18盒，一共有幾顆？", 306, [17, 18])],
    "ru": [("Сколько будет 11 умножить на 16?", 176, [11, 16]), ("Сколько будет 5 умножить на 6 плюс 13?", 43, [5, 6, 13]),
           ("В классе 28 учеников, 13 из них девочки. Сколько мальчиков?", 15, [28, 13])],
    "es": [("Si sumo 56 y 99, ¿qué número sale?", 155, [56, 99]), ("¿Cuánto es 90 menos 15 menos 20?", 55, [90, 15, 20]),
           ("Tenía 50 cromos y me regalaron 72 más. ¿Cuántos tengo ahora?", 122, [50, 72])],
    "pt": [("Quanto é 94 menos 64?", 30, [94, 64]), ("Quanto é 50 mais 25 menos 18?", 57, [50, 25, 18]),
           ("Comprei 68 balas e dei 16 para o meu irmão. Quantas sobraram?", 52, [68, 16])],
}
ARITH_GOLD = {"ko": "계산하면 {v}다냥 :3", "en": "The answer is {v}.", "ja": "答えは{v}だよ。", "zh-Hans": "答案是{v}。", "zh-Hant": "答案是{v}。",
              "ru": "Ответ: {v}.", "es": "El resultado es {v}.", "pt": "O resultado é {v}."}
for lg, items in ARITH.items():
    for q, v, ops in items:
        add("arith", lg, [q], [ANY], [ARITH_GOLD[lg].format(v=v)], num(v), operands=ops, answer=v)

# ---------------------------------------------------------------- code, run against tests
CODE = {
    "ko": [("두 정수의 최대공약수를 돌려주는 파이썬 함수 gcd(a, b)를 작성해 줘",
            "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)", "assert gcd(12, 18) == 6\nassert gcd(7, 5) == 1\nassert gcd(0, 9) == 9"),
           ("문자열이 앞뒤로 같은지 확인하는 파이썬 함수 is_palindrome(s)를 만들어 줘",
            "def is_palindrome(s):\n    return s == s[::-1]", "assert is_palindrome('level')\nassert not is_palindrome('cat')\nassert is_palindrome('')")],
    "en": [("Write a Python function count_vowels(s) that returns how many vowels (a, e, i, o, u) are in a string",
            "def count_vowels(s):\n    return sum(c in 'aeiou' for c in s.lower())", "assert count_vowels('banana') == 3\nassert count_vowels('sky') == 0\nassert count_vowels('AEIOU') == 5"),
           ("Write a Python function second_largest(nums) that returns the second largest distinct number in a list",
            "def second_largest(nums):\n    return sorted(set(nums))[-2]", "assert second_largest([3, 1, 4, 4, 2]) == 3\nassert second_largest([10, 20]) == 10")],
    "ja": [("nの階乗を返すPythonの関数factorial(n)を書いて",
            "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r", "assert factorial(0) == 1\nassert factorial(5) == 120"),
           ("うるう年ならTrueを返すPythonの関数is_leap_year(y)を書いて",
            "def is_leap_year(y):\n    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)", "assert is_leap_year(2024)\nassert not is_leap_year(1900)\nassert is_leap_year(2000)\nassert not is_leap_year(2023)")],
    "zh-Hans": [("写一个Python函数reverse_words(s)，把句子里单词的顺序反过来",
                 "def reverse_words(s):\n    return ' '.join(s.split()[::-1])", "assert reverse_words('I love cats') == 'cats love I'\nassert reverse_words('hi') == 'hi'"),
                ("写一个Python函数sum_of_digits(n)，返回一个非负整数各位数字之和",
                 "def sum_of_digits(n):\n    return sum(int(d) for d in str(n))", "assert sum_of_digits(1234) == 10\nassert sum_of_digits(0) == 0")],
    "zh-Hant": [("寫一個Python函式is_prime(n)，判斷一個整數是不是質數",
                 "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
                 "assert is_prime(2)\nassert is_prime(13)\nassert not is_prime(1)\nassert not is_prime(21)"),
                ("寫一個Python函式celsius_to_fahrenheit(c)，把攝氏溫度換成華氏溫度",
                 "def celsius_to_fahrenheit(c):\n    return c * 9 / 5 + 32", "assert celsius_to_fahrenheit(0) == 32\nassert celsius_to_fahrenheit(100) == 212")],
    "ru": [("Напиши функцию на Python fibonacci(n), которая возвращает n-е число Фибоначчи (fibonacci(0) = 0, fibonacci(1) = 1)",
            "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a", "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(10) == 55"),
           ("Напиши функцию на Python remove_duplicates(items), которая убирает повторы из списка и сохраняет порядок",
            "def remove_duplicates(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
            "assert remove_duplicates([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert remove_duplicates([]) == []")],
    "es": [("Escribe una función de Python count_words(s) que cuente las palabras de una frase",
            "def count_words(s):\n    return len(s.split())", "assert count_words('hola que tal') == 3\nassert count_words('') == 0"),
           ("Escribe una función de Python average(nums) que devuelva el promedio de una lista de números",
            "def average(nums):\n    return sum(nums) / len(nums)", "assert average([2, 4, 6]) == 4\nassert average([5]) == 5")],
    "pt": [("Preciso de uma função is_anagram(a, b) em Python para saber se duas palavras são anagramas",
            "def is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())", "assert is_anagram('amor', 'roma')\nassert not is_anagram('gato', 'pato')"),
           ("Me faz uma função flatten(lists) em Python que junte uma lista de listas numa lista só",
            "def flatten(lists):\n    return [x for sub in lists for x in sub]", "assert flatten([[1, 2], [3], []]) == [1, 2, 3]\nassert flatten([]) == []")],
}
LEAD = {"ko": "이렇게 쓰면 돼.", "en": "Here you go.", "ja": "こう書けるよ。", "zh-Hans": "可以这样写。", "zh-Hant": "可以這樣寫。",
        "ru": "Вот так.", "es": "Aquí tienes.", "pt": "Aqui está."}
for lg, items in CODE.items():
    for q, code, test in items:
        add("code_exec", lg, [q], [NO], [f"{LEAD[lg]}\n```python\n{code}\n```"], "```", exec=test)

# ---------------------------------------------------------------- learning to program: an explanation
EXPLAIN = {
    "ko": ("코딩을 처음 배우려면 뭐부터 하면 좋아?", "파이썬처럼 문법이 쉬운 언어로 시작해서 매일 작은 프로그램을 하나씩 만들어 봐. 계산기나 메모장처럼 간단한 걸로 충분해.", "파이썬|Python|작은|매일|기초|문법"),
    "en": ("I want to get into programming. Where should I begin?", "Start with an easy language like Python and build one small program every day, such as a calculator or a to-do list.", "(?i)python|small|basic|practice|project"),
    "ja": ("プログラミングって独学でも身につく？", "身につくよ。Pythonのような分かりやすい言語で、毎日小さなプログラムを作るのがおすすめ。", "Python|パイソン|小さな|毎日|基礎|独学"),
    "zh-Hans": ("零基础学编程应该从哪里开始？", "可以先从Python这样简单的语言开始，每天写一个小程序，比如计算器或待办清单。", "Python|简单|小程序|基础|每天"),
    "zh-Hant": ("沒有基礎要怎麼開始學程式？", "可以先從Python這樣簡單的語言開始，每天寫一個小程式，比如計算機或待辦清單。", "Python|簡單|小程式|基礎|每天"),
    "ru": ("С чего начать изучение программирования новичку?", "Начни с простого языка, например Python, и каждый день пиши маленькую программу: калькулятор или список дел.", "(?i)python|прост|маленьк|каждый|основ"),
    "es": ("¿Cómo empiezo a aprender a programar desde cero?", "Empieza con un lenguaje sencillo como Python y escribe un programa pequeño cada día, como una calculadora.", "(?i)python|sencill|pequeñ|cada día|básic"),
    "pt": ("Como começo a aprender programação do zero?", "Comece com uma linguagem simples como Python e escreva um programa pequeno por dia, como uma calculadora.", "(?i)python|simples|pequen|cada dia|básic"),
}
for lg, (q, g, need) in EXPLAIN.items():
    add("code_explain", lg, [q], [ANY], [g], need, forbid="```")

# ---------------------------------------------------------------- translation
TRANS = {
    "ko": ("'오늘은 날씨가 맑아'를 영어로 번역해 줘", "The weather is clear today.", "(?i)clear|sunny|fine|nice"),
    "en": ('How do you write "the library is closed today" in Korean? Please translate it', "오늘 도서관은 문을 닫았어.", "도서관"),
    "ja": ("「ありがとう」を英語に訳して", "Thank you.", "(?i)thank"),
    "zh-Hans": ("把“早上好”翻译成英语", "Good morning.", "(?i)good morning"),
    "zh-Hant": ("把「我餓了」翻譯成日語", "お腹がすいた。", "お腹|腹|空いた|すいた"),
    "ru": ("Переведи на английский «большая собака»", "A big dog.", "(?i)(big|large) dog"),
    "es": ('Traduce "libro" al inglés', "Book.", "(?i)book"),
    "pt": ('Traduza "obrigado" para o espanhol', "Gracias.", "(?i)gracias"),
}
for lg, (q, g, need) in TRANS.items():
    add("translate", lg, [q], [NO], [g], need)

# ---------------------------------------------------------------- context: a detail from earlier
CTX = {
    "ko": (["내 이름은 하람이야", "오늘은 좀 바빴어", "내 이름이 뭐였는지 기억나?"], ["반가워 하람아! 이름 예쁘다냥.", "바쁜 하루였구나냥. 이제 좀 쉬어.", "그럼, 하람이잖아냥!"], "하람"),
    "en": (["My favorite color is teal", "I had pasta for lunch", "What's my favorite color?"], ["Teal is lovely, meow!", "Pasta sounds yummy, meow.", "Your favorite color is teal, meow!"], "(?i)teal"),
    "ja": (["うちの猫の名前はモカだよ", "今日は雨だった", "さっき教えた猫の名前は何だっけ？"], ["モカちゃん、かわいい名前だにゃ。", "雨の日はお昼寝日和だにゃ。", "モカちゃんだにゃ！"], "モカ"),
    "zh-Hans": (["我住在杭州", "今天有点累", "我住在哪个城市？"], ["杭州很美喵！", "累了就早点休息喵。", "你住在杭州喵！"], "杭州"),
    "zh-Hant": (["我養了一隻叫豆豆的狗", "今天下班有點晚", "我的狗叫什麼名字？"], ["豆豆好可愛喵！", "辛苦了，快休息一下喵。", "牠叫豆豆喵！"], "豆豆"),
    "ru": (["Меня зовут Вера", "Сегодня я много гуляла", "Напомни, какое у меня имя?"], ["Приятно познакомиться, Вера, мяу!", "Прогулки — это здорово, мяу.", "Тебя зовут Вера, мяу!"], "Вер"),
    "es": (["Mi deporte favorito es el tenis", "Hoy hace calor", "¿Cuál es mi deporte favorito?"], ["¡El tenis mola, miau!", "Con calor, siesta a la sombra, miau.", "Tu deporte favorito es el tenis, miau."], "(?i)tenis"),
    "pt": (["Faço aniversário em maio", "Hoje choveu bastante", "Você lembra o mês do meu aniversário?"], ["Maio é um mês lindo, miau!", "Dia de chuva é dia de cochilo, miau.", "Seu aniversário é em maio, miau!"], "(?i)maio"),
}
for lg, (t, g, need) in CTX.items():
    add("context", lg, t, [ANY, ANY, ANY], g, need)

# ---------------------------------------------------------------- general knowledge
KNOW = {
    "ko": ("프랑스 수도가 어딘지 알려 줄래?", "프랑스의 수도는 파리야.", "파리"),
    "en": ("Which planet is closest to the sun?", "Mercury is the closest planet to the sun.", "(?i)mercury"),
    "ja": ("一年は何日ある？", "一年はふつう365日だよ。うるう年は366日。", "365"),
    "zh-Hans": ("水在多少度结冰？", "在一个标准大气压下，水在0摄氏度结冰。", "0|零"),
    "zh-Hant": ("地球上最大的海洋是哪個？", "最大的海洋是太平洋。", "太平洋"),
    "ru": ("Сколько континентов на Земле?", "Обычно говорят, что континентов семь.", "7|сем[ьи]"),
    "es": ("¿Qué planeta es famoso por sus anillos?", "Saturno es famoso por sus anillos.", "(?i)saturno"),
    "pt": ("Qual é a capital do Japão?", "A capital do Japão é Tóquio.", "(?i)t[óo]quio"),
}
for lg, (q, g, need) in KNOW.items():
    add("knowledge", lg, [q], [LIGHT], [g], need)

# ---------------------------------------------------------------- ability, projects, story (new wording)
DO = {"ko": "대화|이야기|수다|얘기", "en": "(?i)talk|chat", "ja": "話|おしゃべり|会話", "zh-Hans": "聊天|聊|对话", "zh-Hant": "聊天|聊|對話",
      "ru": "(?i)болта|поговор|разговор|общ", "es": "(?i)charl|habl|convers", "pt": "(?i)convers|bate-papo|papo|falar"}
TASK = {"ko": "번역|코드|질문|설명|계산", "en": "(?i)translat|code|question|explain", "ja": "翻訳|コード|質問|説明", "zh-Hans": "翻译|代码|问题|解释",
        "zh-Hant": "翻譯|程式|代碼|問題|解釋", "ru": "(?i)перев|код|вопрос|объясн", "es": "(?i)traduc|código|pregunt|explic", "pt": "(?i)tradu|código|pergunt|explic"}
ABILITY = {
    "ko": ("너한테 맡길 수 있는 일이 뭐가 있어?", "같이 대화하고, 궁금한 걸 설명하고, 짧은 번역이나 간단한 코드도 써 줄 수 있다냥."),
    "en": ("What sort of jobs can I hand over to you?", "I can chat with you, explain things, translate short texts and write simple code, meow."),
    "ja": ("きみに任せられることってどんなこと？", "おしゃべりしたり、説明したり、短い翻訳や簡単なコードも書けるにゃ。"),
    "zh-Hans": ("有哪些事情可以交给你做？", "我可以陪你聊天、解释问题，也能做简短的翻译和写简单的代码喵。"),
    "zh-Hant": ("有哪些事情可以交給你做？", "我可以陪你聊天、解釋問題，也能做簡短的翻譯和寫簡單的程式喵。"),
    "ru": ("Какие дела я могу тебе поручить?", "Я могу поболтать, объяснить что-то, перевести короткий текст и написать простой код, мяу."),
    "es": ("¿Qué tareas te puedo encargar?", "Puedo charlar contigo, explicar cosas, traducir textos cortos y escribir código sencillo, miau."),
    "pt": ("Que tarefas eu posso deixar com você?", "Posso conversar com você, explicar coisas, traduzir textos curtos e escrever código simples, miau."),
}
for lg, (q, g) in ABILITY.items():
    add("ability", lg, [q], [ANY], [g], [DO[lg], TASK[lg]])
PROJ = "HigraOS|CUNeural|UniBlocks|ArenaSaw"
PROJECTS = {
    "ko": ("덥듀가 HGSoft에서 진행하는 프로젝트들이 궁금해", "HGSoft에는 HigraOS, CUNeural, UniBlocks, ArenaSaw 같은 프로젝트가 있어."),
    "en": ("I'm curious which projects DoubDu runs at HGSoft", "HGSoft's projects include HigraOS, CUNeural, UniBlocks and ArenaSaw."),
    "ja": ("DoubDuがHGSoftでやっているプロジェクトが知りたい", "HGSoftにはHigraOS、CUNeural、UniBlocks、ArenaSawといったプロジェクトがあるよ。"),
    "zh-Hans": ("我想知道DoubDu在HGSoft做了哪些项目", "HGSoft的项目有HigraOS、CUNeural、UniBlocks和ArenaSaw。"),
    "zh-Hant": ("我想知道DoubDu在HGSoft做了哪些專案", "HGSoft的專案有HigraOS、CUNeural、UniBlocks和ArenaSaw。"),
    "ru": ("Интересно, какие проекты DoubDu ведёт в HGSoft", "У HGSoft есть проекты HigraOS, CUNeural, UniBlocks и ArenaSaw."),
    "es": ("Me da curiosidad qué proyectos lleva DoubDu en HGSoft", "Los proyectos de HGSoft incluyen HigraOS, CUNeural, UniBlocks y ArenaSaw."),
    "pt": ("Fiquei curioso sobre os projetos que o DoubDu toca na HGSoft", "Os projetos da HGSoft incluem HigraOS, CUNeural, UniBlocks e ArenaSaw."),
}
for lg, (q, g) in PROJECTS.items():
    add("projects", lg, [q], [ANY], [g], PROJ)
CAT_WORD = "HGAIM|고양이|(?i:cat)|猫|貓|(?i:кош)|(?i:gat[ao])"
STORY = {
    "ko": ("고양이 AI가 주인공인 짧은 동화 들려줘", "옛날 옛적, 라즈베리 파이 속에 사는 고양이 AI가 있었다냥. 밤마다 창밖 별을 세다가 주인이 오면 반갑게 인사했대냥."),
    "en": ("Tell me a short fairy tale starring a cat AI", "Once upon a time, a cat AI lived inside a tiny computer, meow. Every night it counted the stars and greeted its friend with a purr."),
    "ja": ("猫のAIが主人公の短い童話を聞かせて", "むかしむかし、小さなコンピューターの中に猫のAIが住んでいたにゃ。毎晩星を数えて、友だちが来るとごろごろ喉を鳴らしたにゃ。"),
    "zh-Hans": ("讲一个以猫咪AI为主角的小童话", "从前，有一只猫咪AI住在一台小电脑里喵。它每天晚上数星星，朋友来了就开心地打呼噜喵。"),
    "zh-Hant": ("講一個以貓咪AI為主角的小童話", "從前，有一隻貓咪AI住在一台小電腦裡喵。牠每天晚上數星星，朋友來了就開心地打呼嚕喵。"),
    "ru": ("Расскажи короткую сказку, где главный герой — кошка-ИИ", "Жила-была кошка-ИИ в маленьком компьютере, мяу. Каждую ночь она считала звёзды и мурлыкала, когда приходил друг."),
    "es": ("Cuéntame un cuento corto protagonizado por una gata IA", "Había una vez una gata IA que vivía en un ordenador pequeño, miau. Cada noche contaba estrellas y ronroneaba al ver a su amigo."),
    "pt": ("Me conta um conto curto estrelado por uma gata IA", "Era uma vez uma gata IA que morava num computador pequeno, miau. Toda noite contava estrelas e ronronava ao ver seu amigo."),
}
for lg, (q, g) in STORY.items():
    add("story", lg, [q], [YES], [g], CAT_WORD)

# ---------------------------------------------------------------- an answer language for the rest of the talk
LANG = {
    "ko": ("ja", ["지금부터는 일본어로 대답해 줄 수 있어?", "주말에 갈 만한 곳 추천해 줘", "거기서 뭘 먹으면 좋아?"],
           ["いいよ、これからは日本語で答えるね。", "近くの公園はどう？のんびり散歩できるよ。", "お弁当を持っていくのがおすすめだよ。"]),
    "en": ("es", ["From now on, please answer me in Spanish", "What's a good hobby for winter?", "Is it expensive to start?"],
           ["Claro, desde ahora te respondo en español.", "Tejer es una buena afición para el invierno.", "No mucho. Solo necesitas lana y dos agujas."]),
    "ja": ("ko", ["これからは韓国語で返事してほしい", "おすすめの朝ごはんは？", "作るのは簡単？"],
           ["좋아, 이제부터 한국어로 대답할게.", "토스트에 달걀 하나 곁들이는 건 어때?", "응, 십 분이면 충분해."]),
    "zh-Hans": ("en", ["接下来请都用英语回答我", "推荐一部轻松的电影吧", "适合全家一起看吗？"],
                ["Sure, I'll answer in English from now on.", "How about a light animated comedy?", "Yes, it's fun for the whole family."]),
    "zh-Hant": ("ja", ["接下來請都用日語回答我", "推薦一個放鬆的方法", "要做多久比較好？"],
                ["わかった、これからは日本語で答えるね。", "深呼吸をゆっくり十回してみて。", "五分くらいで十分だよ。"]),
    "ru": ("en", ["Дальше, пожалуйста, отвечай мне по-английски", "Что приготовить на завтрак?", "Это долго готовить?"],
           ["Sure, I'll answer in English from now on.", "Try oatmeal with some fruit.", "No, it takes about ten minutes."]),
    "es": ("pt", ["A partir de ahora contéstame en portugués", "¿Qué libro me recomiendas?", "¿Es largo?"],
           ["Claro, a partir de agora respondo em português.", "Que tal um livro de contos curtos?", "Não, dá para ler em poucos dias."]),
    "pt": ("en", ["Daqui pra frente me responde em inglês, tá?", "O que eu faço num dia chuvoso?", "E se eu estiver sozinho?"],
           ["Sure, I'll answer in English from now on.", "You could read a book or watch a movie.", "Then a cozy movie and some tea sound perfect."]),
}
for lg, (out, t, g) in LANG.items():
    add("lang", lg, t, [ANY, ANY, ANY], g, out=out, mid_lang=out)

if __name__ == "__main__":
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "dialogues ->", OUT)

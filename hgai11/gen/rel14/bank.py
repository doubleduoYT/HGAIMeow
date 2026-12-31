"""REL-14 banks: context facts whose values are drawn at random (names, numbers, places, things), so that a
dialogue can only be answered by taking the value from the conversation, never from a memorised sentence.

REL-13 trained context with ten fixed values per kind; on new wordings every model, REL12A included, recalled
none of them (reports/release/rel13/RESULTS.md). Here a value is new in nearly every dialogue.
"""
from __future__ import annotations

import random

L = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")


def row(*xs):
    assert len(xs) == 8, xs[0]
    return dict(zip(L, xs))


# ---------------------------------------------------------------- random values
KO_SYL = "가나다라마바사아자차카타파하고노도로모보소오조초코토포호구누두루무부수우주추쿠투푸후지리미비시이니키은진민서윤하준현우연희솔별빛"
JA_KANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン"
ZH_CHAR = "安宁春冬明亮云海天星月光雨晴林山川石松竹梅兰青白小大乐乐欣怡子豪佳宇浩然思远"
LATIN_C = "bdfgklmnprstvz"
LATIN_V = "aeiou"
RU_C = "бвгдзклмнпрств"
RU_V = "аеиоу"
ZH_T = str.maketrans({"宁": "寧", "云": "雲", "乐": "樂", "兰": "蘭", "远": "遠"})


def name(lang: str, rng: random.Random) -> str:
    if lang == "ko":
        return "".join(rng.choice(KO_SYL) for _ in range(rng.choice((2, 2, 3))))
    if lang == "ja":
        return "".join(rng.choice(JA_KANA) for _ in range(rng.choice((2, 3, 3))))
    if lang in ("zh-Hans", "zh-Hant"):
        s = "".join(rng.choice(ZH_CHAR) for _ in range(2))
        return s.translate(ZH_T) if lang == "zh-Hant" else s
    if lang == "ru":
        s = "".join(rng.choice(RU_C) + rng.choice(RU_V) for _ in range(rng.choice((2, 2, 3))))
        return s.capitalize()
    s = "".join(rng.choice(LATIN_C) + rng.choice(LATIN_V) for _ in range(rng.choice((2, 2, 3))))
    return (s + rng.choice(("", "", "n", "s", "l"))).capitalize()


PLACE_FMT = row("{n}동", "{n} Park", "{n}町", "{n}镇", "{n}鎮", "{n}ово", "Villa {n}", "Vila {n}")


def place(lang: str, rng: random.Random) -> str:
    n = name(lang, rng)
    if lang == "ru":
        n = n.rstrip("аеиоу")
    return PLACE_FMT[lang].replace("{n}", n)


THINGS = row("우산;머그컵;손목시계;필통;목도리;이어폰;화분;스케치북;텀블러;모자;장갑;책갈피;헤드폰;지갑;열쇠고리;퍼즐;색연필;담요;베개;물병",
             "umbrella;mug;wristwatch;pencil case;scarf;earphones;flower pot;sketchbook;tumbler;hat;gloves;bookmark;headphones;wallet;keyring;puzzle;crayons;blanket;pillow;water bottle",
             "傘;マグカップ;腕時計;筆箱;マフラー;イヤホン;植木鉢;スケッチブック;タンブラー;帽子;手袋;しおり;ヘッドホン;財布;キーホルダー;パズル;色鉛筆;毛布;枕;水筒",
             "雨伞;马克杯;手表;笔袋;围巾;耳机;花盆;素描本;保温杯;帽子;手套;书签;头戴耳机;钱包;钥匙扣;拼图;彩色铅笔;毯子;枕头;水壶",
             "雨傘;馬克杯;手錶;筆袋;圍巾;耳機;花盆;素描本;保溫杯;帽子;手套;書籤;頭戴耳機;錢包;鑰匙圈;拼圖;彩色鉛筆;毯子;枕頭;水壺",
             "зонт;кружку;часы;пенал;шарф;наушники;цветочный горшок;скетчбук;термокружку;шапку;перчатки;закладку;плед;кошелёк;брелок;пазл;карандаши;одеяло;подушку;бутылку",
             "un paraguas;una taza;un reloj;un estuche;una bufanda;unos auriculares;una maceta;un cuaderno de dibujo;un termo;un sombrero;unos guantes;un marcapáginas;unos cascos;una cartera;un llavero;un puzle;unos lápices de colores;una manta;una almohada;una botella",
             "um guarda-chuva;uma caneca;um relógio;um estojo;um cachecol;uns fones;um vaso;um caderno de desenho;um copo térmico;um chapéu;umas luvas;um marcador;uns headphones;uma carteira;um chaveiro;um quebra-cabeça;uns lápis de cor;uma manta;um travesseiro;uma garrafa")


def thing(lang, rng):
    return rng.choice(THINGS[lang].split(";"))


def number(lang, rng):
    return str(rng.choice((rng.randrange(10, 100), rng.randrange(100, 1000), rng.randrange(100, 1000), rng.randrange(1000, 10000))))


def has_batchim(word: str) -> bool:
    c = word[-1]
    if "가" <= c <= "힣":
        return (ord(c) - 0xAC00) % 28 != 0
    if c.isdigit():
        return c in "013678"
    return False


def josa(word: str, pair: str) -> str:
    """word + the right particle: josa("보리", "이야/야") -> "보리야"."""
    a, b = pair.split("/")
    return word + (a if has_batchim(word) else b)


# ---------------------------------------------------------------- context kinds
# S statements ({x} value, {s} species for pets), Q questions later, A answers. Korean particles: {x:이야/야}.
SPECIES = row("강아지;고양이;햄스터;토끼;앵무새", "dog;cat;hamster;rabbit;parrot", "犬;猫;ハムスター;うさぎ;インコ", "狗;猫;仓鼠;兔子;鹦鹉",
              "狗;貓;倉鼠;兔子;鸚鵡", "собака;кошка;хомяк;кролик;попугай", "perro;gato;hámster;conejo;loro", "cachorro;gato;hamster;coelho;papagaio")
KINDS = {
    "pet": dict(
        S=[row("우리 집 {s} 이름은 {x:이야/야}", "Our {s} is called {x}", "うちの{s}の名前は{x}だよ", "我家的{s}叫{x}", "我家的{s}叫{x}",
               "Нашу питомицу ({s}) зовут {x}", "Nuestro {s} se llama {x}", "Nosso {s} se chama {x}"),
           row("새로 {s}를 키우게 됐는데 이름은 {x:으로/로} 했어", "We got a new {s} and named it {x}", "新しく{s}を飼い始めて、{x}って名前にしたの",
               "我新养了一只{s}，取名{x}", "我新養了一隻{s}，取名{x}", "У нас новый питомец ({s}), назвали {x}",
               "Tenemos un {s} nuevo y le pusimos {x}", "Temos um {s} novo e demos o nome de {x}")],
        Q=[row("우리 집 {s} 이름이 뭐였지?", "What's our {s} called again?", "うちの{s}の名前、何だっけ？", "我家的{s}叫什么来着？", "我家的{s}叫什麼來著？",
               "Как зовут нашего питомца ({s})?", "¿Cómo se llama nuestro {s}?", "Qual é o nome do nosso {s}?"),
           row("내가 말한 {s} 이름 기억나?", "Do you remember the name of my {s}?", "わたしの{s}の名前、覚えてる？", "还记得我的{s}叫什么吗？",
               "還記得我的{s}叫什麼嗎？", "Помнишь, как зовут моего питомца ({s})?", "¿Recuerdas cómo se llama mi {s}?", "Lembra o nome do meu {s}?")],
        A=[row("{x:이라고/라고} 했어.", "You said {x}.", "{x}って言っていたよ。", "你说叫{x}。", "你說叫{x}。", "Ты сказал: {x}.", "Dijiste {x}.", "Você disse {x}."),
           row("{x}! 아까 말해 줬잖아.", "{x}! You told me earlier.", "{x}だよ。さっき教えてくれたね。", "{x}！你刚才告诉过我。", "{x}！你剛才告訴過我。",
               "{x}! Ты же говорил.", "¡{x}! Me lo dijiste antes.", "{x}! Você me contou agora há pouco.")]),
    "person": dict(
        S=[row("새로 온 동료 이름은 {x:이야/야}", "The new colleague's name is {x}", "新しく来た同僚の名前は{x}さんだよ", "新来的同事叫{x}", "新來的同事叫{x}",
               "Нового коллегу зовут {x}", "La nueva compañera se llama {x}", "A nova colega se chama {x}"),
           row("오늘 {x:이라는/라는} 사람을 처음 만났어", "Today I met someone called {x} for the first time", "今日{x}さんっていう人に初めて会った",
               "今天第一次见到一个叫{x}的人", "今天第一次見到一個叫{x}的人", "Сегодня я впервые встретил человека по имени {x}",
               "Hoy conocí a alguien que se llama {x}", "Hoje conheci uma pessoa chamada {x}")],
        Q=[row("내가 말한 그 사람 이름이 뭐였지?", "What was that person's name I mentioned?", "わたしが話したあの人の名前、何だっけ？",
               "我说的那个人叫什么来着？", "我說的那個人叫什麼來著？", "Как звали того человека, о котором я говорил?",
               "¿Cómo se llamaba la persona de la que te hablé?", "Qual era o nome da pessoa que eu mencionei?"),
           row("그 사람 이름 기억해?", "Do you remember their name?", "その人の名前、覚えてる？", "你记得那个人的名字吗？", "你記得那個人的名字嗎？",
               "Помнишь имя того человека?", "¿Te acuerdas de su nombre?", "Você lembra o nome dela?")],
        A=[row("{x:이라고/라고} 했어.", "You said {x}.", "{x}さんって言っていたよ。", "你说叫{x}。", "你說叫{x}。", "Ты сказал: {x}.", "Dijiste {x}.", "Você disse {x}."),
           row("{x}! 기억하고 있어.", "{x}. I remember.", "{x}さんだよね。覚えてるよ。", "{x}，我记得。", "{x}，我記得。", "{x}. Я помню.", "{x}. Lo recuerdo.", "{x}. Eu lembro.")]),
    "number": dict(
        S=[row("내 사물함 번호는 {x}번이야", "My locker number is {x}", "わたしのロッカーは{x}番だよ", "我的储物柜是{x}号", "我的置物櫃是{x}號",
               "Мой номер шкафчика — {x}", "Mi taquilla es la número {x}", "Meu armário é o número {x}"),
           row("이번에 이사한 집 호수는 {x}호야", "The flat I just moved into is number {x}", "引っ越した部屋は{x}号室なの", "我新搬的房间是{x}号",
               "我新搬的房間是{x}號", "Я переехал в квартиру номер {x}", "El piso al que me mudé es el {x}", "O apartamento para onde me mudei é o {x}")],
        Q=[row("내가 말한 번호가 몇 번이었지?", "What was the number I told you?", "わたしが言った番号、何番だっけ？", "我说的号码是多少来着？",
               "我說的號碼是多少來著？", "Какой номер я тебе называл?", "¿Qué número te dije?", "Qual número eu te disse?"),
           row("아까 말한 번호 기억나?", "Do you remember the number from before?", "さっきの番号、覚えてる？", "还记得刚才的号码吗？", "還記得剛才的號碼嗎？",
               "Помнишь номер, который я сказал?", "¿Recuerdas el número de antes?", "Lembra o número de antes?")],
        A=[row("{x}번이라고 했어.", "You said {x}.", "{x}番って言っていたよ。", "你说是{x}号。", "你說是{x}號。", "Ты сказал: {x}.", "Dijiste el {x}.", "Você disse {x}."),
           row("{x}! 기억하고 있어.", "It was {x}.", "{x}だったね。", "是{x}。", "是{x}。", "Это был {x}.", "Era el {x}.", "Era o {x}.")]),
    "place": dict(
        S=[row("이번 주말에 {x}에 놀러 가", "This weekend I'm going to {x}", "今週末は{x}に遊びに行くの", "这个周末我要去{x}玩", "這個週末我要去{x}玩",
               "В эти выходные я еду в {x}", "Este fin de semana voy a {x}", "Neste fim de semana vou para {x}"),
           row("나 요즘 {x}에서 살아", "I live in {x} these days", "最近は{x}に住んでいるの", "我最近住在{x}", "我最近住在{x}",
               "Сейчас я живу в {x}", "Ahora vivo en {x}", "Agora eu moro em {x}")],
        Q=[row("내가 어디라고 했지?", "Where did I say that was?", "わたし、どこって言ったっけ？", "我刚才说的是哪里？", "我剛才說的是哪裡？",
               "Какое место я назвал?", "¿Qué sitio te dije?", "Que lugar eu falei?"),
           row("아까 말한 곳 이름 기억나?", "Do you remember the place I mentioned?", "さっき話した場所の名前、覚えてる？", "还记得我说的那个地方吗？",
               "還記得我說的那個地方嗎？", "Помнишь место, которое я упомянул?", "¿Recuerdas el lugar que te dije?", "Lembra o lugar que eu mencionei?")],
        A=[row("{x:이라고/라고} 했어.", "You said {x}.", "{x}って言っていたよ。", "你说是{x}。", "你說是{x}。", "Ты сказал: {x}.", "Dijiste {x}.", "Você disse {x}."),
           row("{x}! 기억하고 있어.", "{x}. I remember.", "{x}だよね。", "{x}，我记得。", "{x}，我記得。", "{x}. Я помню.", "{x}. Lo recuerdo.", "{x}. Eu lembro.")]),
    "thing": dict(
        S=[row("생일 선물로 {x:을/를} 받았어", "I got {x} as a birthday present", "誕生日プレゼントに{x}をもらったの", "我生日收到了{x}", "我生日收到了{x}",
               "На день рождения мне подарили {x}", "Por mi cumpleaños me regalaron {x}", "No meu aniversário ganhei {x}"),
           row("어제 가게에서 {x:을/를} 샀어", "Yesterday I bought {x} at the shop", "昨日お店で{x}を買ったよ", "我昨天在店里买了{x}", "我昨天在店裡買了{x}",
               "Вчера я купил в магазине {x}", "Ayer compré {x} en la tienda", "Ontem comprei {x} na loja")],
        Q=[row("내가 뭐 받았다고 했지? 아니면 산 거였나?", "What did I say I got?", "わたし、何をもらったって言ったっけ？", "我说我得到了什么？",
               "我說我得到了什麼？", "Что, я сказал, у меня появилось?", "¿Qué dije que tenía nuevo?", "O que eu disse que ganhei ou comprei?"),
           row("아까 말한 물건이 뭐였더라?", "What was the thing I mentioned?", "さっき話した物、何だった？", "刚才我说的东西是什么？", "剛才我說的東西是什麼？",
               "Что за вещь я упоминал?", "¿Qué era lo que te mencioné?", "Qual era a coisa que eu mencionei?")],
        A=[row("{x:이라고/라고} 했어.", "You said {x}.", "{x}って言っていたよ。", "你说是{x}。", "你說是{x}。", "Ты сказал: {x}.", "Dijiste {x}.", "Você disse {x}."),
           row("{x}! 기억하고 있어.", "{x}. I remember.", "{x}だよね。", "{x}，我记得。", "{x}，我記得。", "{x}. Я помню.", "{x}. Lo recuerdo.", "{x}. Eu lembro.")]),
}
VALUE = {"pet": name, "person": name, "number": number, "place": place, "thing": thing}

# replies to the statement: some repeat the value (copying it is part of what is learned), some do not
ACK = row("알겠어, 기억해 둘게!;오, 그렇구나! 더 얘기해 줘.;좋다! 어떤 느낌이야?;{x}! 기억해 둘게.;{x:이구나/구나}! 멋지다.",
          "Got it, I'll remember!;Oh, nice! Tell me more.;Sounds lovely! How do you feel about it?;{x}! I'll remember that.;{x}, great!",
          "わかった、覚えておくね！;へえ、そうなんだ！もっと聞かせて。;いいね！どんな感じ？;{x}だね！覚えておく。;{x}、すてき！",
          "好的，我记住了！;哦，原来如此！再多说点。;真好！感觉怎么样？;{x}！我记住了。;{x}，真不错！",
          "好的，我記住了！;哦，原來如此！再多說點。;真好！感覺怎麼樣？;{x}！我記住了。;{x}，真不錯！",
          "Понял, запомню!;О, как здорово! Расскажи ещё.;Звучит отлично! Как тебе?;{x}! Запомню.;{x} — здорово!",
          "¡Entendido, lo recordaré!;¡Qué bien! Cuéntame más.;¡Suena genial! ¿Qué tal?;¡{x}! Lo recordaré.;{x}, ¡qué bien!",
          "Entendi, vou lembrar!;Que legal! Me conta mais.;Que bom! Como você se sente?;{x}! Vou lembrar.;{x}, que legal!")


def fmt(t: str, lang: str, **kv) -> str:
    """Fills {x}, {s} and Korean particle slots {x:이야/야}."""
    import re
    for k, v in kv.items():
        if lang == "ko":
            t = re.sub(r"\{" + k + r":([^}/]+/[^}]+)\}", lambda m: josa(v, m.group(1)), t)
        t = t.replace("{" + k + "}", v)
    if lang in ("en", "es", "pt", "ru"):
        t = re.sub(r"^([¡¿]?)(\w)", lambda m: m.group(1) + m.group(2).upper(), t)   # "una botella. ..." -> "Una botella. ..."
    return t


# ---------------------------------------------------------------- Korean inputs without meaning
JAMO = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣㅐㅔ"
PUNCT = ["…", "……", "??", "?!", "!!!", ".", "..", "~~", ";;", "ㅋ?", "ㅠㅠ?"]
KO_CLARIFY = ["무슨 뜻인지 잘 모르겠어. 다시 한 번 말해 줄래?", "키보드가 잘못 눌린 걸까? 하고 싶은 말을 적어 줘.",
              "음, 어떤 말인지 알아보기 어려워. 조금만 더 자세히 써 줄래?", "혹시 오타야? 뭐라고 하려던 건지 알려 줘.",
              "글자가 섞인 것 같아. 무엇을 이야기하고 싶어?", "잘 못 알아들었어. 궁금한 걸 문장으로 써 줄래?",
              "응? 무슨 말인지 모르겠어. 다시 써 줄 수 있어?", "읽기 어려운 글자네. 하고 싶은 말이 뭐야?",
              "어떤 걸 말하려는 건지 궁금해. 한 번만 더 써 줄래?", "이건 내가 아는 말이 아니야. 다른 말로 설명해 줄래?"]
KO_CLARIFY_PUNCT = ["하고 싶은 말이 있어? 편하게 말해 줘.", "말줄임표만 왔네. 무슨 일 있어?", "응, 듣고 있어. 무슨 이야기를 하고 싶어?",
                    "부호만 보내 줬네. 궁금한 게 있으면 적어 줘.", "어떤 마음인지 궁금해. 조금 더 말해 줄래?"]


def jamo_mash(rng):
    k = rng.random()
    if k < 0.5:
        return "".join(rng.choice(JAMO) for _ in range(rng.randint(2, 8)))
    if k < 0.7:
        return rng.choice(JAMO) * rng.randint(3, 6) if rng.random() < 0.5 else rng.choice(JAMO) + rng.choice(JAMO)
    s = "".join(rng.choice(JAMO) for _ in range(rng.randint(2, 4)))
    return s + rng.choice(KO_SYL)

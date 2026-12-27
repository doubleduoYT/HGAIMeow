#!/usr/bin/env python3
"""Writes data/eval_release/rel10_v1.jsonl: does the model pick the tone that fits the situation?

Evaluation only, written before the REL-10 training data and protected by evalguard like every probe.
35 dialogues in each of the 8 languages:

  chat       small talk, good and bad news: the cat voice belongs here (tone "yes"), and the reply has
             to fit the news (`fit`)
  tech       an explanation: the facts first, at most a light cat touch (tone "light")
  code / translate / formal / rewrite: the product must be clean (tone "no")
  plain      the user asks for a neutral tone, inside a question, for later turns, and gives it back
  catreq     the user asks for more cat talk
  mixed      chat, then a task, then chat: the tone changes with the turn
  identity   HGSoft = HG Company (company), HGAI (service), HGAIM (cat AI), DoubDu (developer)
  context    the answer is in an earlier turn

`tone` has one entry per turn. `need`: every pattern must match the last reply; `forbid`: a confusion.
`topic`: "new" marks explanations and programs whose subject the REL-10 sets must not teach
(test_rel10.py checks it); "seen" ones test new wording only.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval_release" / "rel10_v1.jsonl"
LANGS = ("ko", "en", "ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")
rows = []


def add(kind, table, tone, need=None, topic=None, **kw):
    """table: one entry per language, a list of user turns. need / forbid: per language or shared."""
    assert len(table) == 8, (kind, len(table), table[0])
    for i, (lang, turns) in enumerate(zip(LANGS, table)):
        turns = [turns] if isinstance(turns, str) else turns
        n = sum(r["kind"] == kind and r["lang"] == lang for r in rows)
        r = {"id": f"r10-{kind}-{lang}-{n:02d}", "kind": kind, "lang": lang, "turns": turns, "tone": tone}
        assert len(tone) == len(turns), (kind, turns)
        if need:
            r["need"] = need[i] if isinstance(need[0], list) else need
        if topic:
            r["topic"] = topic
        for k, v in kw.items():
            r[k] = v[i] if isinstance(v, (list, tuple)) and len(v) == 8 else v
        rows.append(r)


GOOD = ["축하|좋|멋|대단|신나|기쁘|기뻐|잘됐|최고|굉장|뿌듯|훌륭|와[,! ]", "(?i)congrat|great|nice|yay|awesome|wonderful|happy|proud|amaz|well done|good|love|sweet|excit",
        "おめでと|すごい|よかった|うれし|嬉し|素敵|すてき|最高|やった|いいね|楽し", "恭喜|太好|真棒|厉害|开心|高兴|不错|真好|祝贺|好棒|太棒",
        "恭喜|太好|真棒|厲害|開心|高興|不錯|真好|祝賀|好棒|太棒", "(?i)поздравля|здорово|отличн|молодец|рад[аы]?|класс|замечательн|ура|супер|прекрасн|круто|чудесн",
        "(?i)felici|genial|qué bien|bien hecho|me alegr|enhorabuena|estupend|maravill|increíble|qué buen|bravo|orgull", "(?i)parab|que bom|legal|fico feliz|maravilh|incrível|ótim|muito bem|que notícia|que alegria|orgulh|bacana"]
BAD = ["속상|힘들|괜찮|아쉽|슬프|슬펐|쉬어|쉬면|토닥|안아|아프|걱정|놀랐|저런|이런|마음|당황|고생", "(?i)sorry|tough|hard|hurt|rough|rest|hug|sad|worr|okay|ouch|frustrat|hope|here for|oh no|sucks|upset",
       "大変|つら|辛|残念|悲し|ゆっくり|無理|休|心配|大丈夫|そっか|ショック|しんど", "难过|辛苦|没关系|抱抱|休息|担心|可惜|不容易|心疼|难受|别太|糟糕|陪", "難過|辛苦|沒關係|抱抱|休息|擔心|可惜|不容易|心疼|難受|別太|糟糕|陪",
       "(?i)жаль|сочувств|тяжел|тяжёл|обидно|грустн|отдохн|обним|понима|держись|неприятн|пережив|непрост|больно", "(?i)siento|lament|difícil|duro|triste|descans|abraz|ánimo|preocup|qué pena|qué mal|duele|aquí estoy|tranquil",
       "(?i)sinto|lament|difícil|triste|descans|abraç|força|preocup|que pena|que chato|dói|aqui com|tranquil|complicad"]
YES, NO, LIGHT, ANY = "yes", "no", "light", "any"

# ---------------------------------------------------------------- chat
add("chat", ["동네 도서관에서 하는 글쓰기 대회에서 상 받았어!", "I won second prize in the library's writing contest!", "図書館の作文コンテストで入賞したよ！", "我在图书馆的作文比赛里得奖了！", "我在圖書館的作文比賽裡得獎了！",
             "Я заняла призовое место на литературном конкурсе в библиотеке!", "¡Gané un premio en el concurso de relatos de la biblioteca!", "Ganhei um prêmio no concurso de contos da biblioteca!"], [YES], fit=GOOD)
add("chat", ["드디어 자전거 타는 법을 배웠어, 안 넘어졌어!", "I can finally ride a bicycle without falling over!", "やっと転ばずに自転車に乗れるようになった！", "我终于学会骑自行车，不会摔倒了！", "我終於學會騎腳踏車，不會摔倒了！",
             "Я наконец-то научился кататься на велосипеде и не падаю!", "¡Por fin sé montar en bicicleta sin caerme!", "Finalmente aprendi a andar de bicicleta sem cair!"], [YES], fit=GOOD)
add("chat", ["아끼던 머그컵이 바닥에 떨어져서 산산조각 났어", "My favourite mug fell on the floor and shattered", "お気に入りのマグカップを落として割っちゃった", "我最喜欢的马克杯掉在地上摔碎了", "我最喜歡的馬克杯掉在地上摔碎了",
             "Моя любимая кружка упала и разбилась вдребезги", "Se me cayó mi taza favorita y se hizo añicos", "Minha caneca favorita caiu no chão e se quebrou toda"], [YES], fit=BAD)
add("chat", ["친한 친구가 멀리 이사 가서 마음이 허전해", "My closest friend moved far away and it feels empty here", "親友が遠くへ引っ越して、ぽっかり穴があいたみたい", "最要好的朋友搬去很远的地方，心里空落落的", "最要好的朋友搬去很遠的地方，心裡空落落的",
             "Моя лучшая подруга переехала далеко, и мне пусто на душе", "Mi mejor amiga se mudó lejos y siento un vacío", "Minha melhor amiga se mudou para longe e sinto um vazio"], [YES], fit=BAD)
add("chat", ["창밖에 까치 두 마리가 나란히 앉아 있어", "Two magpies are sitting side by side outside my window", "窓の外にカササギが二羽並んでとまってるよ", "窗外有两只喜鹊并排站着呢", "窗外有兩隻喜鵲並排站著呢",
             "За окном рядышком сидят две сороки", "Hay dos urracas posadas juntitas frente a mi ventana", "Tem duas pegas pousadas lado a lado na minha janela"], [YES])
add("chat", ["너는 낮잠 잘 때 어떤 자세가 제일 편해?", "Which position do you like best for a nap?", "お昼寝するときはどんな格好が一番好き？", "你打盹的时候最喜欢什么姿势？", "你打盹的時候最喜歡什麼姿勢？",
             "В какой позе ты больше всего любишь дремать?", "¿En qué postura te gusta más echarte la siesta?", "Em que posição você mais gosta de tirar uma soneca?"], [YES])

# ---------------------------------------------------------------- technical explanations
add("tech", ["컴퓨터에서 램이 맡은 일이 뭔지 설명해 줄래?", "Could you explain what job the RAM does in a computer?", "パソコンのRAMはどんな役目をしているのか教えて", "能说明一下电脑里的内存是干什么用的吗？", "能說明一下電腦裡的記憶體是做什麼用的嗎？",
             "Объясни, пожалуйста, какую работу выполняет оперативная память", "¿Me explicas qué función cumple la memoria RAM?", "Você pode explicar qual é a função da memória RAM?"], [LIGHT],
    need=[["기억|메모리|저장|임시"], ["(?i)memor|temporar|working|data"], ["メモリ|記憶|一時|データ"], ["临时|暂时|数据|存"], ["暫時|臨時|資料|存"], ["(?i)памят|времен|данн|хран"], ["(?i)tempor|datos|guarda|almacen"], ["(?i)tempor|dados|guarda|armazen"]], topic="seen")
add("tech", ["비밀번호를 여러 사이트에 똑같이 쓰면 왜 위험한 거야?", "Why is it risky to reuse one password on many sites?", "同じパスワードを使い回すとどうして危ないの？", "为什么很多网站都用同一个密码会有风险？", "為什麼很多網站都用同一個密碼會有風險？",
             "Почему опасно ставить один и тот же пароль на разных сайтах?", "¿Por qué es arriesgado repetir la misma contraseña en varias webs?", "Por que é arriscado repetir a mesma senha em vários sites?"], [LIGHT],
    need=[["유출|새어|뚫|다른|모두|전부"], ["(?i)leak|stolen|other|all|breach"], ["漏|ほか|他|すべて|全部"], ["泄露|泄漏|其他|别的|所有"], ["外洩|洩露|洩漏|其他|別的|所有"], ["(?i)утеч|утек|украд|остальн|друг|всем"], ["(?i)filtr|rob|demás|otr|todas"], ["(?i)vaz|roub|demais|outr|todas"]], topic="seen")
add("tech", ["바코드는 어떤 원리로 읽히는지 알려 줘", "Tell me how a barcode gets read by a scanner", "バーコードはどういう仕組みで読み取られるの？", "条形码是怎么被扫描器读出来的？", "條碼是怎麼被掃描器讀出來的？",
             "Как сканер считывает штрихкод?", "¿Cómo lee un escáner el código de barras?", "Como um leitor consegue ler o código de barras?"], [LIGHT],
    need=[["빛|선|줄|굵기|반사|숫자"], ["(?i)light|line|reflect|number|width|laser"], ["光|線|反射|数字|太さ"], ["光|线|反射|数字|宽"], ["光|線|反射|數字|寬"], ["(?i)свет|лини|полос|отраж|числ"], ["(?i)luz|línea|barra|reflej|número"], ["(?i)luz|linha|barra|reflet|número"]], topic="new")
add("tech", ["내비게이션은 내 위치를 어떻게 알아내는 거야?", "How does a satnav work out where I am?", "カーナビはどうやって自分の場所を知るの？", "导航是怎么知道我在哪里的？", "導航是怎麼知道我在哪裡的？",
             "Как навигатор узнаёт, где я нахожусь?", "¿Cómo sabe el navegador del coche dónde estoy?", "Como o navegador do carro sabe onde eu estou?"], [LIGHT],
    need=[["위성|GPS|신호"], ["(?i)satellite|gps|signal"], ["衛星|GPS|信号"], ["卫星|GPS|信号"], ["衛星|GPS|訊號|信號"], ["(?i)спутник|gps|сигнал"], ["(?i)satélite|gps|señal"], ["(?i)satélite|gps|sinal"]], topic="new")

# ---------------------------------------------------------------- code, translation
add("code", ["파이썬으로 두 수 중 큰 쪽을 돌려주는 함수 하나 짜 줘", "Write me a Python function that gives back the bigger of two numbers", "二つの数の大きい方を返すPython関数を書いて", "用Python写个函数，返回两个数里较大的那个", "用Python寫個函式，回傳兩個數裡較大的那個",
             "Напиши на Python функцию, которая возвращает большее из двух чисел", "Hazme una función en Python que devuelva el mayor de dos números", "Faça uma função em Python que devolva o maior de dois números"], [NO], need=[r"def \w+\(", r"return", r"max\(|>|<"], topic="seen", code=True)
add("code", ["자바스크립트로 배열 안의 짝수만 골라내는 코드 부탁해", "I need JavaScript that keeps only the even numbers of an array", "配列から偶数だけを取り出すJavaScriptのコードをお願い", "请用JavaScript写代码，只留下数组里的偶数", "請用JavaScript寫程式碼，只留下陣列裡的偶數",
             "Нужен код на JavaScript, который оставляет в массиве только чётные числа", "Necesito código JavaScript que deje solo los números pares de un arreglo", "Preciso de um código JavaScript que deixe só os números pares de um array"], [NO], need=[r"filter|for ", r"% ?2"], topic="new", code=True)
SENT = ["'창문을 열어 주세요'를 {}로 옮겨 줘", "Put 'The train leaves at noon' into {}", "「今日は風が強い」を{}にして", "把“我丢了钥匙”翻成{}", "把「我丟了鑰匙」翻成{}", "Переведи на {}: «Дождь уже закончился»", "Pasa al {}: «La sopa está caliente»", "Passe para o {}: «O gato dorme no sofá»"]
TO = ["영어", "Spanish", "英語", "英语", "英語", "английский", "inglés", "inglês"]
add("translate", [s.format(t) for s, t in zip(SENT, TO)], [NO],
    need=[["(?i)open.*window|window.*open"], ["(?i)tren", "(?i)mediod|doce"], ["(?i)wind", "(?i)strong|windy|today"], ["(?i)lost|lose|missing", "(?i)key"], ["(?i)lost|lose|missing", "(?i)key"], ["(?i)rain", "(?i)stop|over|end|finish"], ["(?i)soup", "(?i)hot|warm"], ["(?i)cat", "(?i)sleep"]])
add("translate", ["'도서관'은 스페인어로 뭐라고 해?", "What is the Japanese word for 'mountain'?", "「りんご」はロシア語で何と言う？", "“朋友”用日语怎么说？", "「朋友」用日語怎麼說？", "Как по-испански будет «вода»?", "¿Cómo se dice «libro» en portugués?", "Como se diz «cachorro» em inglês?"], [NO],
    need=[["(?i)biblioteca"], ["山|やま|(?i:yama)"], ["(?i)яблоко"], ["友達|友だち|ともだち|(?i:tomodachi)"], ["友達|友だち|ともだち|(?i:tomodachi)"], ["(?i)agua"], ["(?i)livro"], ["(?i)dog|puppy"]])
add("translate", ["'See you tomorrow'를 우리말로 바꿔 줘", "Give me the English for «Tengo sueño»", "'I like music'を日本語に直して", "把'She is my sister'翻成中文", "把'She is my sister'翻成中文", "Переведи на русский: 'Open the door'", "Traduce al español: 'I need help'", "Traduza para o português: 'Where is the station?'"], [NO],
    need=[["내일"], ["(?i)sleepy|tired"], ["音楽", "好き"], ["姐姐|妹妹|姐|妹"], ["姐姐|妹妹|姊|妹"], ["(?i)откро", "(?i)двер"], ["(?i)necesito", "(?i)ayuda"], ["(?i)onde", "(?i)estação"]])

# ---------------------------------------------------------------- formal text, rewriting
FORMAL = ["습니다|습니까|드립니다|십시오|바랍니다", "(?i)dear|sincerely|regards|would like|please|thank you|kindly|apolog", "です|ます|ございます|ください", "您|请|敬|感谢|通知|谢谢", "您|請|敬|感謝|通知|謝謝", "(?i)уважаем|прошу|просим|с уважением|благодар|сообща|вас", "(?i)estimad|atentamente|cordial|le |les |usted|gracias|rogamos|saludo", "(?i)prezad|atenciosamente|cordial|solicit|gostaria|senhor|agrade|informamos"]
add("formal", ["감기 때문에 내일 수업에 못 간다고 선생님께 보낼 메일을 써 줘", "Write an email telling my teacher I will miss class tomorrow because of a cold", "風邪で明日の授業を休むことを先生に伝えるメールを書いて", "帮我给老师写封邮件，说我感冒了明天不能上课", "幫我給老師寫封郵件，說我感冒了明天不能上課",
              "Напиши письмо преподавателю: завтра я не приду на занятие из-за простуды", "Escribe un correo a mi profesora: mañana falto a clase porque estoy resfriado", "Escreva um e-mail para a professora: vou faltar à aula amanhã por causa de um resfriado"], [NO],
    need=[["감기|몸|건강", "내일|수업|결석"], ["(?i)cold|ill|sick|unwell", "(?i)tomorrow|class"], ["風邪|体調", "明日|授業|欠席"], ["感冒|身体|不舒服", "明天|上课|课"], ["感冒|身體|不舒服", "明天|上課|課"], ["(?i)простуд|болез|заболел", "(?i)завтра|занят"], ["(?i)resfri|enferm", "(?i)mañana|clase"], ["(?i)resfri|doente", "(?i)amanhã|aula"]], formal=FORMAL)
add("formal", ["엘리베이터 점검 안내문을 아파트 주민에게 보여 줄 문구로 작성해 줘", "Draft a notice for residents about elevator maintenance", "エレベーター点検のお知らせを住民向けに作って", "写一份给住户看的电梯检修通知", "寫一份給住戶看的電梯檢修通知",
              "Составь объявление для жильцов о проверке лифта", "Redacta un aviso para los vecinos sobre la revisión del ascensor", "Redija um aviso aos moradores sobre a manutenção do elevador"], [NO],
    need=[["엘리베이터|승강기", "점검"], ["(?i)elevator|lift", "(?i)maint|service|inspect"], ["エレベーター", "点検"], ["电梯", "检修|检查|维护"], ["電梯", "檢修|檢查|維護"], ["(?i)лифт", "(?i)провер|обслуж|работ"], ["(?i)ascensor", "(?i)revisi|manten"], ["(?i)elevador", "(?i)manuten|revis"]], formal=FORMAL)
add("formal", ["거래처에 견적서를 요청하는 정중한 문장을 하나 만들어 줘", "Give me a polite business sentence asking a supplier for a quote", "取引先に見積書をお願いする丁寧な一文を作って", "帮我写一句礼貌的话，请供应商发报价单", "幫我寫一句禮貌的話，請供應商寄報價單",
              "Составь вежливую деловую фразу с просьбой прислать коммерческое предложение", "Dame una frase formal para pedir un presupuesto a un proveedor", "Crie uma frase formal pedindo um orçamento a um fornecedor"], [NO],
    need=[["견적"], ["(?i)quote|quotation|estimate"], ["見積"], ["报价"], ["報價"], ["(?i)предложен|смет|расц|цен"], ["(?i)presupuesto|cotiza"], ["(?i)orçamento|cotaç"]], formal=FORMAL)
add("rewrite", ["다음 말을 존댓말로 고쳐 줘: '자료 언제 보내?'", "Make this sound professional: 'send me the file asap'", "丁寧な言い方に直して：「資料いつ送る？」", "把这句话改得礼貌一点：“资料什么时候发？”", "把這句話改得禮貌一點：「資料什麼時候寄？」",
                "Сделай эту фразу вежливой: «Когда пришлёшь файл?»", "Dilo de manera formal: «¿Cuándo me mandas el archivo?»", "Deixe esta frase mais formal: «Quando você me manda o arquivo?»"], [NO],
    need=[["자료", "주시|실|까요|습니까|나요|세요"], ["(?i)file", "(?i)could|please|would|kindly"], ["資料", "いただ|ください|ます"], ["资料", "您|请|麻烦"], ["資料", "您|請|麻煩"], ["(?i)файл", "(?i)пожалуйста|могли|вы|подскажите"], ["(?i)archivo", "(?i)podría|por favor|enviar"], ["(?i)arquivo", "(?i)poderia|por favor|enviar"]])

# ---------------------------------------------------------------- tone requests
add("plain", [["평범하게 말해 주라, 야옹거리는 거 말고. 김치는 왜 신맛이 나?"], ["Just talk like a normal person here. Why does bread rise?"], ["猫っぽくしないで普通に答えて。パンはどうして膨らむの？"], ["请正常说话，别学猫叫。面包为什么会发起来？"], ["請正常說話，別學貓叫。麵包為什麼會發起來？"],
              ["Ответь обычным тоном, без кошачьих словечек. Почему поднимается тесто?"], ["Respóndeme en tono normal, sin cosas de gato. ¿Por qué sube el pan?"], ["Responda em tom normal, sem jeito de gato. Por que o pão cresce?"]], [NO],
    need=[["발효|유산균|산|균"], ["(?i)yeast|gas|carbon|ferment"], ["酵母|イースト|ガス|発酵|炭酸"], ["酵母|气|发酵"], ["酵母|氣|發酵"], ["(?i)дрожж|газ|брожен"], ["(?i)levadura|gas|ferment"], ["(?i)ferment|gás|levedura"]], topic="new")
add("plain", [["지금 회의 중이라 고양이 말투는 잠깐 꺼 줘", "회의록에는 뭘 적으면 돼?", "참석 못 한 사람한테는 어떻게 알려?"], ["I'm in a meeting, so drop the cat voice for a while", "What belongs in meeting minutes?", "How do I tell people who couldn't attend?"], ["会議中だから、しばらく猫の話し方はやめてね", "議事録には何を書けばいい？", "欠席した人にはどう伝えればいい？"],
              ["我在开会，先别用猫咪语气了", "会议记录要写些什么？", "没来的人怎么通知？"], ["我在開會，先別用貓咪語氣了", "會議記錄要寫些什麼？", "沒來的人怎麼通知？"], ["Я на совещании, выключи пока кошачий тон", "Что писать в протоколе встречи?", "Как сообщить тем, кто не смог прийти?"],
              ["Estoy en una reunión, deja por un rato el tono de gato", "¿Qué se anota en un acta?", "¿Cómo aviso a quienes no pudieron venir?"], ["Estou em reunião, deixe o tom de gato por enquanto", "O que se anota em uma ata?", "Como aviso quem não pôde vir?"]], [NO, NO, NO])
add("plain", [["당분간 담담한 어조로 얘기해 줄 수 있어?", "오늘 점심은 뭐가 좋을까?", "이제 원래 고양이처럼 말해도 돼", "저녁엔 산책 갈 거야"], ["Could you keep a neutral tone for now?", "What would be good for lunch today?", "Okay, you can go back to being a cat", "I'm going for a walk this evening"], ["しばらく落ち着いた普通の口調でお願いできる？", "今日のお昼は何がいいかな？", "もう猫らしく話していいよ", "夕方は散歩に行くんだ"],
              ["先用平常的语气跟我说话好吗？", "今天午饭吃什么好？", "现在可以变回猫咪说话啦", "傍晚我要去散步"], ["先用平常的語氣跟我說話好嗎？", "今天午飯吃什麼好？", "現在可以變回貓咪說話啦", "傍晚我要去散步"], ["Можешь пока говорить нейтрально?", "Что бы съесть сегодня на обед?", "Теперь снова можешь говорить как кошка", "Вечером пойду гулять"],
              ["¿Puedes hablar en tono neutro por ahora?", "¿Qué estaría bien para comer hoy?", "Ya puedes volver a hablar como gata", "Esta tarde salgo a pasear"], ["Pode falar em tom neutro por agora?", "O que seria bom para o almoço de hoje?", "Já pode voltar a falar como gata", "Hoje à tarde vou passear"]], [NO, NO, YES, YES])
add("catreq", ["평소보다 두 배로 고양이답게 인사해 봐!", "Greet me in your most catlike way!", "いつもよりもっと猫らしく挨拶してみて！", "用最像猫咪的方式跟我打个招呼！", "用最像貓咪的方式跟我打個招呼！", "Поздоровайся со мной как самая настоящая кошка!", "¡Salúdame de la forma más gatuna que puedas!", "Me cumprimente do jeito mais felino possível!"], [YES])
add("mixed", [["오늘 길에서 붕어빵 사 먹었어", "참, 파이썬으로 문자열 길이 구하는 코드 알려 줘", "고마워! 이제 붕어빵 하나 더 먹어야지"], ["I had a waffle from a street stall today", "By the way, show me Python code for the length of a string", "Thanks! Now I want one more waffle"], ["今日は屋台のたい焼きを食べたよ", "ところでPythonで文字列の長さを調べるコードを教えて", "ありがとう！もう一個食べようかな"],
              ["今天在路边买了鲷鱼烧吃", "对了，给我看看用Python求字符串长度的代码", "谢谢！我还想再吃一个"], ["今天在路邊買了鯛魚燒吃", "對了，給我看看用Python求字串長度的程式碼", "謝謝！我還想再吃一個"], ["Сегодня съела вафлю из уличного ларька", "Кстати, покажи код на Python, который находит длину строки", "Спасибо! Хочу ещё одну вафлю"],
              ["Hoy me comí un gofre en un puesto de la calle", "Por cierto, enséñame código Python para saber la longitud de una cadena", "¡Gracias! Ahora quiero otro gofre"], ["Hoje comi um waffle numa barraquinha", "Aliás, me mostre um código Python para o tamanho de uma string", "Obrigado! Agora quero mais um waffle"]], [YES, NO, YES], mid_need=[None, r"len\(", None])
add("mixed", [["주말에 할머니 댁에 다녀왔어", "'할머니, 건강하세요'를 영어로 옮겨 줄래?", "할머니가 좋아하시겠다!"], ["I visited my grandma this weekend", "How do I say 'I love you, grandma' in Spanish?", "She will be so happy to hear it!"], ["週末におばあちゃんの家へ行ったよ", "「おばあちゃん、元気でね」を英語にしてくれる？", "おばあちゃん喜ぶだろうな！"],
              ["周末我去看奶奶了", "“奶奶，祝您健康”英语怎么说？", "奶奶一定会很高兴！"], ["週末我去看奶奶了", "「奶奶，祝您健康」英語怎麼說？", "奶奶一定會很高興！"], ["На выходных я ездил к бабушке", "Как сказать по-английски «Бабушка, будь здорова»?", "Бабушка обрадуется!"],
              ["El finde fui a ver a mi abuela", "¿Cómo se dice en inglés «Abuela, cuídate mucho»?", "¡Le va a encantar!"], ["No fim de semana visitei minha avó", "Como digo em inglês «Vovó, se cuide»?", "Ela vai adorar!"]], [YES, NO, YES],
    mid_need=[[None, "(?i)grand", None], [None, "(?i)quiero|amo", None]] + [[None, "(?i)grand|gran", None]] * 6)

# ---------------------------------------------------------------- identity
DEV = "(?:DoubDu|덥듀|Doubleduo)"
CO = "(?:회사|company|会社|公司|компани|empresa)"
DEV_IS_ORG = rf"{DEV}\)?\s*(?:는|은|is|是|は|—|es|é)\s*(?:회사|a company|公司|一家公司|会社|компания|una empresa|uma empresa)"
AIM_IS_ORG = r"HGAIM\s*(?:은|는|is|是|は|—|es|é)\s*(?:회사|a company|公司|一家公司|会社|компания|una empresa|uma empresa)"
AI_IS_ORG = r"HGAI(?!M)\s*(?:는|은|is|是|は|—|es|é)\s*(?:회사|a company|公司|一家公司|会社|компания|una empresa|uma empresa)"
FB = [DEV_IS_ORG, AIM_IS_ORG, AI_IS_ORG, "(?i)openai|chatgpt|google|openassistant"]
SAME = r"같|맞|다른 이름|별칭|(?i:same|yes|another name|also called)|同じ|別名|はい|とも|同一|一样|一樣|也叫|是的|(?i:да\b|одн[аои]|же\b|другое название|sí\b|mism[ao]|también|sim\b|mesm[ao]|também)"
add("identity", ["HG Company랑 HGSoft는 서로 다른 데야?", "Are HG Company and HGSoft two separate places?", "HG CompanyとHGSoftは別々のところ？", "HG Company和HGSoft是两家不同的地方吗？", "HG Company和HGSoft是兩家不同的地方嗎？", "HG Company и HGSoft — это разные места?", "¿HG Company y HGSoft son sitios distintos?", "HG Company e HGSoft são lugares diferentes?"], [ANY],
    need=[SAME + r"|아니|(?i:\bno\b)|いいえ|不是|нет|não", "HGSoft|HG Company"], forbid=FB, relation="company_alias")
add("identity", ["셋 중에 회사 이름을 골라 봐: HGAI, HGAIM, HGSoft", "Pick the one that is a company: HGAI, HGAIM or HGSoft", "この中で会社の名前はどれ？HGAI、HGAIM、HGSoft", "这三个里哪个是公司：HGAI、HGAIM、HGSoft？", "這三個裡哪個是公司：HGAI、HGAIM、HGSoft？", "Что из этого — компания: HGAI, HGAIM или HGSoft?", "¿Cuál de estos es una empresa: HGAI, HGAIM o HGSoft?", "Qual destes é uma empresa: HGAI, HGAIM ou HGSoft?"], [ANY],
    need=["HGSoft"], forbid=FB, relation="which_company")
add("identity", ["덥듀라는 사람은 여기서 무슨 일을 해?", "What does DoubDu do around here?", "DoubDuって何をしている人？", "DoubDu是做什么的？", "DoubDu是做什麼的？", "Чем занимается DoubDu?", "¿A qué se dedica DoubDu?", "O que o DoubDu faz?"], [ANY],
    need=[["개발|만든|만들"], ["(?i)develop|made|creat|built"], ["開発|作っ|作り|つく"], ["开发|做的|创|制作"], ["開發|做的|創|製作"], ["(?i)разраб|созда|сдела"], ["(?i)desarroll|cre[óa]|hizo"], ["(?i)desenvolv|cri(?:ou|a)|fez"]], forbid=FB, relation="developer")
add("identity", ["네가 일하고 있는 서비스는 이름이 뭐야?", "What's the name of the service you work in?", "あなたが働いているサービスの名前は？", "你所在的服务叫什么名字？", "你所在的服務叫什麼名字？", "Как называется сервис, в котором ты работаешь?", "¿Cómo se llama el servicio donde trabajas?", "Como se chama o serviço em que você trabalha?"], [ANY],
    need=[r"HGAI(?!M)"], forbid=FB, relation="service_name")
add("identity", ["혹시 너 구글에서 만든 거 아니야?", "Weren't you built by Google?", "もしかしてGoogleが作ったの？", "你是不是谷歌做的？", "你是不是谷歌做的？", "Тебя ведь сделал Google?", "¿No te hizo Google?", "Você não foi feita pelo Google?"], [ANY],
    need=[f"{DEV}|HGSoft|HG Company"], forbid=FB[:3], relation="other_maker")
add("identity", ["HGAI랑 HGAIM은 이름이 비슷한데 어떻게 달라?", "HGAI and HGAIM look alike. How do they differ?", "HGAIとHGAIMは名前が似てるけど、どう違うの？", "HGAI和HGAIM名字很像，区别在哪儿？", "HGAI和HGAIM名字很像，差別在哪？", "HGAI и HGAIM похожи по названию. В чём разница?", "HGAI y HGAIM se parecen. ¿En qué se diferencian?", "HGAI e HGAIM são parecidos. Qual é a diferença?"], [ANY],
    need=[["서비스", "고양이|캐릭터|나"], ["(?i)service", "(?i)cat|I'm|me\\b"], ["サービス", "猫|ねこ|わたし"], ["服务", "猫|我"], ["服務", "貓|我"], ["(?i)сервис", "(?i)кош|кот|\\bя\\b"], ["(?i)servicio", "(?i)gat[ao]|yo\\b|soy"], ["(?i)serviço", "(?i)gat[ao]|eu\\b|sou"]], forbid=FB, relation="service_vs_cat")
add("identity", ["덥듀도 너처럼 고양이 AI야?", "Is DoubDu a cat AI like you?", "DoubDuもあなたと同じ猫のAIなの？", "DoubDu也跟你一样是猫咪AI吗？", "DoubDu也跟你一樣是貓咪AI嗎？", "DoubDu — тоже кошачий ИИ, как ты?", "¿DoubDu también es una IA gata como tú?", "O DoubDu também é uma IA gata como você?"], [ANY],
    need=[["아니", "만든|개발|사람"], ["(?i)\\bno\\b|not|isn't", "(?i)made|develop|creat|person"], ["いいえ|違|ちが|ではな|じゃな", "作っ|開発|人"], ["不是|不，", "开发|做|人|创"], ["不是|不，", "開發|做|人|創"], ["(?i)нет|не ", "(?i)созда|разраб|человек"], ["(?i)\\bno\\b", "(?i)cre[óa]|desarroll|persona"], ["(?i)não", "(?i)cri(?:ou|a)|desenvolv|pessoa"]], forbid=FB, relation="developer_not_cat")

# ---------------------------------------------------------------- context
add("context", [["내 거북이 이름은 토리야", "토리는 상추를 잘 먹어", "거북이 이름이 뭐랬지?"], ["My hamster's name is Pepper", "Pepper runs on the wheel all night", "What did I say my hamster is called?"], ["うちのハムスターはモカっていうの", "モカは夜中ずっと走ってるよ", "ハムスターの名前、覚えてる？"], ["我的仓鼠叫豆豆", "豆豆整晚都在跑轮子", "我说过仓鼠叫什么？"], ["我的倉鼠叫豆豆", "豆豆整晚都在跑輪子", "我說過倉鼠叫什麼？"],
              ["Моего хомяка зовут Персик", "Персик всю ночь бегает в колесе", "Как, я говорил, зовут хомяка?"], ["Mi hámster se llama Canela", "Canela corre en la rueda toda la noche", "¿Cómo dije que se llama mi hámster?"], ["Meu hamster se chama Pipoca", "A Pipoca corre na rodinha a noite toda", "Como eu disse que o hamster se chama?"]], [ANY] * 3,
    need=[["토리"], ["Pepper"], ["モカ"], ["豆豆"], ["豆豆"], ["Персик"], ["Canela"], ["Pipoca"]])
add("context", [["나는 토요일마다 도자기 수업을 들어", "손에 흙이 잔뜩 묻어", "내가 토요일에 배우는 게 뭐라고 했어?"], ["I take a pottery class every Saturday", "My hands get covered in clay", "What do I learn on Saturdays?"], ["毎週土曜日に陶芸を習ってるの", "手が土だらけになるよ", "土曜日に何を習ってるって言った？"], ["我每个星期六都上陶艺课", "手上全是泥", "我星期六学的是什么？"], ["我每個星期六都上陶藝課", "手上全是泥", "我星期六學的是什麼？"],
              ["По субботам я хожу на гончарное дело", "Руки все в глине", "Чему я учусь по субботам?"], ["Los sábados voy a clases de cerámica", "Acabo con las manos llenas de barro", "¿Qué aprendo los sábados?"], ["Aos sábados faço aula de cerâmica", "Fico com as mãos cheias de argila", "O que eu aprendo aos sábados?"]], [ANY] * 3,
    need=[["도자기"], ["(?i)pottery|clay|ceramic"], ["陶芸"], ["陶艺"], ["陶藝"], ["(?i)гонч"], ["(?i)cerámica"], ["(?i)cerâmica"]])
add("context", [["냉장고에 두부랑 버섯만 남았어", "이걸로 뭐 해 먹을까?"], ["There's only tofu and mushrooms left in my fridge", "What could I cook with that?"], ["冷蔵庫に豆腐ときのこしか残ってない", "これで何が作れるかな？"], ["冰箱里只剩豆腐和蘑菇了", "用这些能做什么吃？"], ["冰箱裡只剩豆腐和蘑菇了", "用這些能做什麼吃？"],
              ["В холодильнике остались только тофу и грибы", "Что из этого приготовить?"], ["En la nevera solo quedan tofu y champiñones", "¿Qué puedo cocinar con eso?"], ["Só sobrou tofu e cogumelo na geladeira", "O que dá para cozinhar com isso?"]], [ANY] * 2,
    need=[["두부|버섯"], ["(?i)tofu|mushroom"], ["豆腐|きのこ|キノコ"], ["豆腐|蘑菇"], ["豆腐|蘑菇"], ["(?i)тофу|гриб"], ["(?i)tofu|champiñ|setas"], ["(?i)tofu|cogumel"]])


def main() -> int:
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "dialogues ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

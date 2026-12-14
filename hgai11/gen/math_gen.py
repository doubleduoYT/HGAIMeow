"""Basic math dialogues: every answer is computed, with the working shown.

Twelve problem types (adding, taking away, groups, sharing, change, percent,
average, clock time, units, simple equations, rectangles, order of operations)
in eight languages, two or more phrasings each, with items and names that need
the right counters and plural forms (Korean 개/자루/권, Japanese 個/本/冊,
Chinese 个/支/本, Russian 1 яблоко / 2 яблока / 5 яблок).
"""
from __future__ import annotations

from .common import iya, josa, record

# item: ko (noun, counter), en (sg, pl), ja (noun, counter), zh (noun, measure), ru (one, few, many), es (sg, pl), pt (sg, pl)
ITEMS = [
    {"ko": ("사과", "개"), "en": ("apple", "apples"), "ja": ("りんご", "個"), "zh-Hans": ("苹果", "个"),
     "zh-Hant": ("蘋果", "個"), "ru": ("яблоко", "яблока", "яблок"), "es": ("manzana", "manzanas"), "pt": ("maçã", "maçãs")},
    {"ko": ("연필", "자루"), "en": ("pencil", "pencils"), "ja": ("鉛筆", "本"), "zh-Hans": ("铅笔", "支"),
     "zh-Hant": ("鉛筆", "支"), "ru": ("карандаш", "карандаша", "карандашей"), "es": ("lápiz", "lápices"), "pt": ("lápis", "lápis")},
    {"ko": ("공책", "권"), "en": ("notebook", "notebooks"), "ja": ("ノート", "冊"), "zh-Hans": ("笔记本", "本"),
     "zh-Hant": ("筆記本", "本"), "ru": ("тетрадь", "тетради", "тетрадей"), "es": ("cuaderno", "cuadernos"), "pt": ("caderno", "cadernos")},
    {"ko": ("쿠키", "개"), "en": ("cookie", "cookies"), "ja": ("クッキー", "枚"), "zh-Hans": ("饼干", "块"),
     "zh-Hant": ("餅乾", "塊"), "ru": ("печенье", "печенья", "печений"), "es": ("galleta", "galletas"), "pt": ("biscoito", "biscoitos")},
    {"ko": ("구슬", "개"), "en": ("marble", "marbles"), "ja": ("ビー玉", "個"), "zh-Hans": ("玻璃球", "个"),
     "zh-Hant": ("玻璃珠", "顆"), "ru": ("шарик", "шарика", "шариков"), "es": ("canica", "canicas"), "pt": ("bolinha de gude", "bolinhas de gude")},
    {"ko": ("귤", "개"), "en": ("orange", "oranges"), "ja": ("みかん", "個"), "zh-Hans": ("橘子", "个"),
     "zh-Hant": ("橘子", "個"), "ru": ("мандарин", "мандарина", "мандаринов"), "es": ("mandarina", "mandarinas"), "pt": ("tangerina", "tangerinas")},
    {"ko": ("스티커", "장"), "en": ("sticker", "stickers"), "ja": ("シール", "枚"), "zh-Hans": ("贴纸", "张"),
     "zh-Hant": ("貼紙", "張"), "ru": ("наклейка", "наклейки", "наклеек"), "es": ("pegatina", "pegatinas"), "pt": ("adesivo", "adesivos")},
    {"ko": ("꽃", "송이"), "en": ("flower", "flowers"), "ja": ("花", "本"), "zh-Hans": ("花", "朵"),
     "zh-Hant": ("花", "朵"), "ru": ("цветок", "цветка", "цветков"), "es": ("flor", "flores"), "pt": ("flor", "flores")},
    {"ko": ("책", "권"), "en": ("book", "books"), "ja": ("本", "冊"), "zh-Hans": ("书", "本"),
     "zh-Hant": ("書", "本"), "ru": ("книга", "книги", "книг"), "es": ("libro", "libros"), "pt": ("livro", "livros")},
    {"ko": ("빵", "개"), "en": ("bun", "buns"), "ja": ("パン", "個"), "zh-Hans": ("面包", "个"),
     "zh-Hant": ("麵包", "個"), "ru": ("булочка", "булочки", "булочек"), "es": ("pan", "panes"), "pt": ("pão", "pães")},
]
NAMES = {
    "ko": ["민지", "서준", "지우", "하린", "도윤", "유나", "시우", "예린", "준호", "수아", "태오", "나연"],
    "en": ["Mia", "Leo", "Emma", "Noah", "Ava", "Liam", "Zoe", "Ben", "Lily", "Sam", "Ella", "Max"],
    "ja": ["さくら", "ゆうと", "はると", "ひな", "そうた", "めい", "りく", "ゆい", "けんた", "あおい"],
    "zh-Hans": ["小明", "小红", "小华", "小丽", "小刚", "小雨", "小美", "小杰"],
    "zh-Hant": ["小明", "小紅", "小華", "小麗", "小剛", "小雨", "小美", "小傑"],
    "ru": ["Аня", "Миша", "Катя", "Саша", "Оля", "Дима", "Маша", "Ваня"],
    "es": ["Lucía", "Mateo", "Sofía", "Diego", "Valeria", "Pablo", "Carmen", "Hugo"],
    "pt": ["Ana", "Pedro", "Beatriz", "Lucas", "Mariana", "Rafael", "Júlia", "Tiago"],
}
MONEY = {"ko": ("원", 100, 500, 3000), "en": ("dollars", 1, 1, 9), "ja": ("円", 10, 50, 400), "zh-Hans": ("元", 1, 2, 15),
         "zh-Hant": ("元", 1, 2, 15), "ru": ("руб.", 10, 20, 200), "es": ("euros", 1, 1, 9), "pt": ("reais", 1, 1, 12)}


def ru_plural(n, forms):
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return forms[1]
    return forms[2]


def qty(lang, n, item):
    f = item[lang]
    if lang == "ko":
        return f"{f[0]} {n}{f[1]}"
    if lang == "ja":
        return f"{f[0]}{n}{f[1]}"
    if lang in ("zh-Hans", "zh-Hant"):
        return f"{n}{f[1]}{f[0]}"
    if lang == "ru":
        return f"{n} {ru_plural(n, f)}"
    return f"{n} {f[0] if n == 1 else f[1]}"


def noun(lang, item, plural=True):
    f = item[lang]
    if lang == "ru":
        return f[2] if plural else f[0]
    if lang in ("en", "es", "pt"):
        return f[1] if plural else f[0]
    return f[0]


def unit(lang, item):
    """Counter alone: 개, 個, 个 ... (for "each"/"per" phrases)."""
    f = item[lang]
    return f[1] if lang in ("ko", "ja", "zh-Hans", "zh-Hant") else ""


# Each problem type returns (values, answer) and per-language (questions, working) templates.
# Placeholders: {n} name, {qa} {qb} {qc} quantities with items, {a} {b} {c} numbers, {it} item noun (plural),
# {u} counter, {m} money unit.

T = {}

T["add"] = {
    "ko": (["{n}는 {qa}를 가지고 있었는데 {qb}를 더 받았어. 이제 모두 몇 {u}야?", "{qa}에 {qb}를 더하면 모두 몇 {u}야?",
            "{n}가 어제 {it} {a}{u}, 오늘 {b}{u}를 샀어. 다 합치면 몇 {u}야?"],
           "{a} + {b} = {c}. 그래서 모두 {c}{u}야."),
    "en": (["{n} had {qa} and got {qb} more. How many {it} does {n} have now?", "What do you get if you add {qb} to {qa}?",
            "{n} bought {qa} yesterday and {qb} today. How many {it} is that in total?"],
           "{a} + {b} = {c}, so that's {qc} in total."),
    "ja": (["{n}は{qa}を持っていて、さらに{qb}もらいました。全部でいくつですか？", "{qa}と{qb}を合わせるといくつ？"],
           "{a} + {b} = {c}なので、全部で{c}{u}です。"),
    "zh-Hans": (["{n}有{qa}，又得到了{qb}。现在一共有多少{u}？", "{qa}加上{qb}一共是多少？"],
                "{a} + {b} = {c}，所以一共是{c}{u}。"),
    "zh-Hant": (["{n}有{qa}，又得到了{qb}。現在一共有多少{u}？", "{qa}加上{qb}一共是多少？"],
                "{a} + {b} = {c}，所以一共是{c}{u}。"),
    "ru": (["У {n_gen} было {qa}, потом добавилось ещё {qb}. Сколько стало всего?", "Сколько будет, если к {a} прибавить {b}?"],
           "{a} + {b} = {c}. Всего: {c}."),
    "es": (["{n} tenía {qa} y le dieron {qb} más. ¿Cuántas cosas tiene ahora?", "Si junto {qa} y {qb}, ¿cuántos son en total?"],
           "{a} + {b} = {c}, así que en total son {c}."),
    "pt": (["{n} tinha {qa} e ganhou mais {qb}. Quantos tem agora?", "Se eu juntar {qa} e {qb}, quantos são no total?"],
           "{a} + {b} = {c}, então no total são {c}."),
}
T["sub"] = {
    "ko": (["{n}는 {qa}를 가지고 있었는데 친구에게 {b}{u}를 줬어. 몇 {u} 남았어?", "{qa} 중에서 {b}{u}를 친구에게 주면 몇 {u}가 남아?"],
           "{a} - {b} = {c}. 남은 건 {c}{u}야."),
    "en": (["{n} had {qa} and gave {b} to a friend. How many are left?", "If I have {qa} and use {b}, how many {it} remain?"],
           "{a} - {b} = {c}, so the remaining count is {c}."),
    "ja": (["{n}は{qa}持っていて、友だちに{b}{u}あげました。残りはいくつ？", "{qa}のうち{b}{u}友だちにあげると、いくつ残りますか？"],
           "{a} - {b} = {c}なので、残りは{c}{u}です。"),
    "zh-Hans": (["{n}有{qa}，送给朋友{b}{u}。还剩多少{u}？", "{qa}送出{b}{u}以后还剩几{u}？"],
                "{a} - {b} = {c}，所以还剩{c}{u}。"),
    "zh-Hant": (["{n}有{qa}，送給朋友{b}{u}。還剩多少{u}？", "{qa}送出{b}{u}以後還剩幾{u}？"],
                "{a} - {b} = {c}，所以還剩{c}{u}。"),
    "ru": (["У {n_gen} было {qa}. {b} из них отдали друзьям. Сколько осталось?", "Сколько останется, если из {a} вычесть {b}?"],
           "{a} − {b} = {c}. Осталось: {c}."),
    "es": (["{n} tenía {qa} y regaló {b}. ¿Cuántos le quedan?", "Si tengo {qa} y uso {b}, ¿cuántos quedan?"],
           "{a} - {b} = {c}, así que quedan {c}."),
    "pt": (["{n} tinha {qa} e deu {b} para um amigo. Quantos sobraram?", "Se eu tenho {qa} e uso {b}, quantos sobram?"],
           "{a} - {b} = {c}, então sobram {c}."),
}
T["mul"] = {
    "ko": (["상자 {a}개에 {it}가 {b}{u}씩 들어 있어. 모두 몇 {u}야?", "{n}는 하루에 {it} {b}{u}를 {a}일 동안 샀어. 전부 몇 {u}야?"],
           "{a} × {b} = {c}. 모두 {c}{u}야."),
    "en": (["There are {a} boxes with {b} {it} in each. How many {it} are there altogether?",
            "{n} buys {b} {it} a day for {a} days. How many is that?"],
           "{a} × {b} = {c}, so there are {qc} altogether."),
    "ja": (["箱が{a}個あって、それぞれに{it}が{b}{u}入っています。全部でいくつ？", "{n}は毎日{it}を{b}{u}ずつ、{a}日間買いました。全部で何{u}？"],
           "{a} × {b} = {c}なので、全部で{c}{u}です。"),
    "zh-Hans": (["有{a}个盒子，每个盒子里有{b}{u}{it}。一共有多少{u}？", "{n}每天买{b}{u}{it}，买了{a}天。一共多少{u}？"],
                "{a} × {b} = {c}，所以一共有{c}{u}。"),
    "zh-Hant": (["有{a}個盒子，每個盒子裡有{b}{u}{it}。一共有多少{u}？", "{n}每天買{b}{u}{it}，買了{a}天。一共多少{u}？"],
                "{a} × {b} = {c}，所以一共有{c}{u}。"),
    "ru": (["Количество коробок — {a}. В каждой коробке по {b} шт. Сколько всего?", "Сколько будет {a} умножить на {b}?"],
           "{a} × {b} = {c}. Всего {c}."),
    "es": (["Hay {a} cajas con {b} {it} cada una. ¿Cuántos hay en total?", "{n} compra {b} {it} al día durante {a} días. ¿Cuántos son?"],
           "{a} × {b} = {c}, así que hay {c} en total."),
    "pt": (["Há {a} caixas com {b} {it} em cada uma. Quantos são no total?", "{n} compra {b} {it} por dia durante {a} dias. Quantos são?"],
           "{a} × {b} = {c}, então são {c} no total."),
}
T["div"] = {
    "ko": (["{it} {a}{u}를 {b}명이 똑같이 나누면 한 명당 몇 {u}야?", "{n}가 {qa}를 친구 {b}명에게 똑같이 나눠 주려고 해. 한 명에게 몇 {u}씩 줘야 해?"],
           "{a} ÷ {b} = {c}. 한 명당 {c}{u}씩이야."),
    "en": (["If {b} people share {qa} equally, how many does each person get?", "{n} wants to split {qa} evenly among {b} friends. How many each?"],
           "{a} ÷ {b} = {c}, so each person gets {c}."),
    "ja": (["{qa}を{b}人で同じ数ずつ分けると、1人いくつ？", "{n}は{qa}を友だち{b}人に同じ数ずつ配ります。1人何{u}？"],
           "{a} ÷ {b} = {c}なので、1人{c}{u}ずつです。"),
    "zh-Hans": (["{a}{u}{it}平均分给{b}个人，每人分几{u}？", "{n}想把{qa}平均分给{b}个朋友，每人几{u}？"],
                "{a} ÷ {b} = {c}，所以每人{c}{u}。"),
    "zh-Hant": (["{a}{u}{it}平均分給{b}個人，每人分幾{u}？", "{n}想把{qa}平均分給{b}個朋友，每人幾{u}？"],
                "{a} ÷ {b} = {c}，所以每人{c}{u}。"),
    "ru": (["{qa} поровну делят на {b} человек. Сколько достанется каждому?", "Сколько будет {a} разделить на {b}?"],
           "{a} : {b} = {c}. Ответ: {c}."),
    "es": (["Si {b} personas se reparten {qa} a partes iguales, ¿cuántos recibe cada una?", "¿Cuánto es {a} entre {b}?"],
           "{a} ÷ {b} = {c}. El resultado es {c}."),
    "pt": (["Se {b} pessoas dividirem {qa} igualmente, quantos cada uma recebe?", "Quanto é {a} dividido por {b}?"],
           "{a} ÷ {b} = {c}. O resultado é {c}."),
}
T["change"] = {
    "ko": (["{it} 한 {u}에 {p}{m}이야. {k}{u}를 사고 {pay}{m}을 냈으면 거스름돈은 얼마야?", "{p}{m}짜리 {it} {k}{u}를 사면서 {pay}{m}을 내면 얼마를 돌려받아?"],
           "먼저 {p} × {k} = {cost}{m}이야. {pay} - {cost} = {c}, 그래서 거스름돈은 {c}{m}이야."),
    "en": (["One {it1} costs {p} {m}. If I buy {k} and pay with {pay} {m}, how much change do I get?",
            "{n} buys {k} {it} at {p} {m} each and pays {pay} {m}. What's the change?"],
           "First, {p} × {k} = {cost} {m}. Then {pay} - {cost} = {c}, so the change is {c} {m}."),
    "ja": (["{it}は1{u}{p}{m}です。{k}{u}買って{pay}{m}出すと、おつりはいくら？"],
           "まず {p} × {k} = {cost}{m}。{pay} - {cost} = {c} なので、おつりは{c}{m}です。"),
    "zh-Hans": (["{it}一{u}{p}{m}，买{k}{u}，付了{pay}{m}，应该找回多少钱？"],
                "先算 {p} × {k} = {cost}{m}，再算 {pay} - {cost} = {c}，所以找回{c}{m}。"),
    "zh-Hant": (["{it}一{u}{p}{m}，買{k}{u}，付了{pay}{m}，應該找回多少錢？"],
                "先算 {p} × {k} = {cost}{m}，再算 {pay} - {cost} = {c}，所以找回{c}{m}。"),
    "ru": (["Одна штука стоит {p} {m} Я покупаю {k} и плачу {pay} {m} Сколько сдачи?"],
           "Сначала {p} × {k} = {cost} {m} Потом {pay} − {cost} = {c}. Сдача: {c} {m}"),
    "es": (["Un {it1} cuesta {p} {m}. Si compro {k} y pago con {pay} {m}, ¿cuánto me devuelven?"],
           "Primero, {p} × {k} = {cost} {m}. Luego, {pay} - {cost} = {c}, así que el cambio es de {c} {m}."),
    "pt": (["Um {it1} custa {p} {m}. Se eu comprar {k} e pagar com {pay} {m}, quanto recebo de troco?"],
           "Primeiro, {p} × {k} = {cost} {m}. Depois, {pay} - {cost} = {c}, então o troco é de {c} {m}."),
}
T["percent"] = {
    "ko": (["{b}의 {a}%는 얼마야?", "{b}{m}짜리 물건을 {a}% 할인하면 얼마야?"],
           ["{b} × {a} ÷ 100 = {c}. 그래서 {c}{x}야.", "할인 금액은 {b} × {a} ÷ 100 = {d}{m}이야. {b} - {d} = {c}, 그래서 {c}{m}이야."]),
    "en": (["What is {a}% of {b}?", "Something costs {b} {m} and it's {a}% off. What's the new price?"],
           ["{b} × {a} ÷ 100 = {c}, so it's {c}.", "The discount is {b} × {a} ÷ 100 = {d} {m}. {b} - {d} = {c}, so it costs {c} {m}."]),
    "ja": (["{b}の{a}%はいくつ？", "{b}{m}の品物が{a}%引きだと、いくら？"],
           ["{b} × {a} ÷ 100 = {c}なので、{c}です。", "値引きは {b} × {a} ÷ 100 = {d}{m}。{b} - {d} = {c} なので、{c}{m}です。"]),
    "zh-Hans": (["{b}的{a}%是多少？", "原价{b}{m}的东西降价{a}%，现在多少钱？"],
                ["{b} × {a} ÷ 100 = {c}，所以是{c}。", "优惠了 {b} × {a} ÷ 100 = {d}{m}，{b} - {d} = {c}，所以现在是{c}{m}。"]),
    "zh-Hant": (["{b}的{a}%是多少？", "原價{b}{m}的東西降價{a}%，現在多少錢？"],
                ["{b} × {a} ÷ 100 = {c}，所以是{c}。", "優惠了 {b} × {a} ÷ 100 = {d}{m}，{b} - {d} = {c}，所以現在是{c}{m}。"]),
    "ru": (["Сколько будет {a}% от {b}?", "Товар стоит {b} {m} Скидка {a}%. Какая новая цена?"],
           ["{b} × {a} : 100 = {c}. Ответ: {c}.", "Скидка: {b} × {a} : 100 = {d} {m} {b} − {d} = {c}. Новая цена: {c} {m}"]),
    "es": (["¿Cuánto es el {a}% de {b}?", "Algo cuesta {b} {m} y tiene un {a}% de descuento. ¿Cuánto cuesta ahora?"],
           ["{b} × {a} ÷ 100 = {c}, así que es {c}.", "El descuento es {b} × {a} ÷ 100 = {d} {m}. {b} - {d} = {c}, así que cuesta {c} {m}."]),
    "pt": (["Quanto é {a}% de {b}?", "Uma coisa custa {b} {m} e está com {a}% de desconto. Quanto fica?"],
           ["{b} × {a} ÷ 100 = {c}, então é {c}.", "O desconto é {b} × {a} ÷ 100 = {d} {m}. {b} - {d} = {c}, então fica {c} {m}."]),
}
T["average"] = {
    "ko": (["{n}의 시험 점수가 {s1}점, {s2}점, {s3}점이야. 평균은 몇 점이야?", "{s1}, {s2}, {s3}의 평균은?"],
           "먼저 다 더하면 {s1} + {s2} + {s3} = {tot}. 3으로 나누면 {tot} ÷ 3 = {c}. 평균은 {c}{pt}야."),
    "en": (["{n} scored {s1}, {s2} and {s3} on three tests. What's the average?", "What is the average of {s1}, {s2} and {s3}?"],
           "Add them: {s1} + {s2} + {s3} = {tot}. Divide by 3: {tot} ÷ 3 = {c}. The average is {c}."),
    "ja": (["{n}のテストの点数は{s1}点、{s2}点、{s3}点です。平均は何点？"],
           "まず合計 {s1} + {s2} + {s3} = {tot}。3で割ると {tot} ÷ 3 = {c}。平均は{c}点です。"),
    "zh-Hans": (["{n}三次考试分别得了{s1}分、{s2}分和{s3}分，平均分是多少？"],
                "先加起来 {s1} + {s2} + {s3} = {tot}，再除以3：{tot} ÷ 3 = {c}。平均分是{c}分。"),
    "zh-Hant": (["{n}三次考試分別得了{s1}分、{s2}分和{s3}分，平均分是多少？"],
                "先加起來 {s1} + {s2} + {s3} = {tot}，再除以3：{tot} ÷ 3 = {c}。平均分是{c}分。"),
    "ru": (["У {n_gen} за три теста {s1}, {s2} и {s3} баллов. Какой средний балл?"],
           "Складываем: {s1} + {s2} + {s3} = {tot}. Делим на 3: {tot} : 3 = {c}. Средний балл: {c}."),
    "es": (["{n} sacó {s1}, {s2} y {s3} en tres exámenes. ¿Cuál es la media?"],
           "Sumamos: {s1} + {s2} + {s3} = {tot}. Dividimos entre 3: {tot} ÷ 3 = {c}. La media es {c}."),
    "pt": (["{n} tirou {s1}, {s2} e {s3} em três provas. Qual é a média?"],
           "Somamos: {s1} + {s2} + {s3} = {tot}. Dividimos por 3: {tot} ÷ 3 = {c}. A média é {c}."),
}
T["clock"] = {
    "ko": (["영화가 {h}시 {mi}분에 시작해서 {d}분 동안 해. 몇 시 몇 분에 끝나?", "{h}시 {mi}분에 출발해서 {d}분 걸리면 언제 도착해?"],
           "{h}시 {mi}분에서 {d}분이 지나면 {h2}시 {m2}분이야."),
    "en": (["A movie starts at {h}:{mi2} and lasts {d} minutes. When does it end?", "If I leave at {h}:{mi2} and the trip takes {d} minutes, when do I arrive?"],
           "{d} minutes after {h}:{mi2} is {h2}:{m22}."),
    "ja": (["映画は{h}時{mi}分に始まって{d}分間です。何時何分に終わる？"],
           "{h}時{mi}分から{d}分たつと、{h2}時{m2}分です。"),
    "zh-Hans": (["电影{h}点{mi}分开始，放{d}分钟，几点几分结束？"],
                "从{h}点{mi}分再过{d}分钟，是{h2}点{m2}分。"),
    "zh-Hant": (["電影{h}點{mi}分開始，放{d}分鐘，幾點幾分結束？"],
                "從{h}點{mi}分再過{d}分鐘，是{h2}點{m2}分。"),
    "ru": (["Фильм начинается в {h}:{mi2} и идёт {d} минут. Когда он закончится?"],
           "Через {d} минут после {h}:{mi2} будет {h2}:{m22}."),
    "es": (["Una película empieza a las {h}:{mi2} y dura {d} minutos. ¿A qué hora termina?"],
           "{d} minutos después de las {h}:{mi2} son las {h2}:{m22}."),
    "pt": (["Um filme começa às {h}:{mi2} e dura {d} minutos. A que horas termina?"],
           "{d} minutos depois das {h}:{mi2} são {h2}:{m22}."),
}
T["units"] = {
    "ko": (["{a}미터는 몇 센티미터야?", "{t}분은 몇 시간 몇 분이야?", "{kg}킬로그램은 몇 그램이야?"],
           ["1미터는 100센티미터니까 {a} × 100 = {c}. {c}센티미터야.", "60분이 1시간이니까 {t}분은 {hh}시간 {mm}분이야.",
            "1킬로그램은 1000그램이니까 {kg} × 1000 = {g}. {g}그램이야."]),
    "en": (["How many centimeters are in {a} meters?", "How many hours and minutes is {t} minutes?", "How many grams is {kg} kilograms?"],
           ["1 meter is 100 centimeters, so {a} × 100 = {c} centimeters.", "60 minutes make an hour, so {t} minutes is {hh} h {mm} min.",
            "1 kilogram is 1000 grams, so {kg} × 1000 = {g} grams."]),
    "ja": (["{a}メートルは何センチメートル？", "{t}分は何時間何分？"],
           ["1メートルは100センチなので、{a} × 100 = {c}センチメートルです。", "60分で1時間なので、{t}分は{hh}時間{mm}分です。"]),
    "zh-Hans": (["{a}米等于多少厘米？", "{t}分钟是几小时几分钟？"],
                ["1米等于100厘米，所以 {a} × 100 = {c}厘米。", "60分钟是1小时，所以{t}分钟是{hh}小时{mm}分钟。"]),
    "zh-Hant": (["{a}公尺等於多少公分？", "{t}分鐘是幾小時幾分鐘？"],
                ["1公尺等於100公分，所以 {a} × 100 = {c}公分。", "60分鐘是1小時，所以{t}分鐘是{hh}小時{mm}分鐘。"]),
    "ru": (["Сколько сантиметров в {a} м?", "Сколько часов и минут в {t} минутах?"],
           ["В 1 метре 100 сантиметров: {a} × 100 = {c} см.", "В часе 60 минут, значит {t} мин = {hh} ч {mm} мин."]),
    "es": (["¿Cuántos centímetros hay en {a} metros?", "¿Cuántas horas y minutos son {t} minutos?"],
           ["1 metro son 100 centímetros, así que {a} × 100 = {c} centímetros.", "Una hora tiene 60 minutos, así que {t} minutos son {hh} h {mm} min."]),
    "pt": (["Quantos centímetros há em {a} metros?", "Quantas horas e minutos são {t} minutos?"],
           ["1 metro tem 100 centímetros, então {a} × 100 = {c} centímetros.", "Uma hora tem 60 minutos, então {t} minutos são {hh} h {mm} min."]),
}
T["equation"] = {
    "ko": (["x + {a} = {b}일 때 x는?", "어떤 수에 {a}를 곱했더니 {b}가 됐어. 어떤 수는?"],
           ["양쪽에서 {a}를 빼면 x = {b} - {a} = {c}야.", "{b} ÷ {a} = {c}. 어떤 수는 {c}야."]),
    "en": (["Solve x + {a} = {b}.", "A number times {a} is {b}. What is the number?"],
           ["Subtract {a} from both sides: x = {b} - {a} = {c}.", "{b} ÷ {a} = {c}, so the number is {c}."]),
    "ja": (["x + {a} = {b} のとき、x はいくつ？", "ある数に{a}をかけたら{b}になりました。ある数は？"],
           ["両辺から{a}を引くと、x = {b} - {a} = {c} です。", "{b} ÷ {a} = {c} なので、ある数は{c}です。"]),
    "zh-Hans": (["x + {a} = {b}，x等于多少？", "一个数乘以{a}得{b}，这个数是多少？"],
                ["两边同时减去{a}：x = {b} - {a} = {c}。", "{b} ÷ {a} = {c}，所以这个数是{c}。"]),
    "zh-Hant": (["x + {a} = {b}，x等於多少？", "一個數乘以{a}得{b}，這個數是多少？"],
                ["兩邊同時減去{a}：x = {b} - {a} = {c}。", "{b} ÷ {a} = {c}，所以這個數是{c}。"]),
    "ru": (["Реши уравнение x + {a} = {b}.", "Какое число, умноженное на {a}, даёт {b}?"],
           ["Вычтем {a} из обеих частей: x = {b} − {a} = {c}.", "{b} : {a} = {c}. Это число {c}."]),
    "es": (["Resuelve x + {a} = {b}.", "Un número multiplicado por {a} da {b}. ¿Cuál es?"],
           ["Restamos {a} a los dos lados: x = {b} - {a} = {c}.", "{b} ÷ {a} = {c}, así que el número es {c}."]),
    "pt": (["Resolva x + {a} = {b}.", "Um número vezes {a} dá {b}. Qual é o número?"],
           ["Subtraímos {a} dos dois lados: x = {b} - {a} = {c}.", "{b} ÷ {a} = {c}, então o número é {c}."]),
}
T["rect"] = {
    "ko": (["가로 {a}cm, 세로 {b}cm인 직사각형의 넓이는?", "가로 {a}m, 세로 {b}m인 방의 둘레는 몇 미터야?"],
           ["넓이는 가로 × 세로라서 {a} × {b} = {c}, {c}제곱센티미터야.", "둘레는 (가로 + 세로) × 2라서 ({a} + {b}) × 2 = {p}미터야."]),
    "en": (["What is the area of a rectangle {a} cm wide and {b} cm long?", "A room is {a} m by {b} m. What is its perimeter?"],
           ["Area = width × length = {a} × {b} = {c} square centimeters.", "Perimeter = (width + length) × 2 = ({a} + {b}) × 2 = {p} meters."]),
    "ja": (["たて{b}cm、よこ{a}cmの長方形の面積は？", "たて{b}m、よこ{a}mの部屋のまわりの長さは？"],
           ["面積はたて × よこなので、{b} × {a} = {c}平方センチメートルです。", "まわりの長さは（たて + よこ）× 2 なので、({b} + {a}) × 2 = {p}メートルです。"]),
    "zh-Hans": (["长{b}厘米、宽{a}厘米的长方形面积是多少？", "一个房间长{b}米、宽{a}米，周长是多少？"],
                ["面积 = 长 × 宽 = {b} × {a} = {c}平方厘米。", "周长 = (长 + 宽) × 2 = ({b} + {a}) × 2 = {p}米。"]),
    "zh-Hant": (["長{b}公分、寬{a}公分的長方形面積是多少？", "一個房間長{b}公尺、寬{a}公尺，周長是多少？"],
                ["面積 = 長 × 寬 = {b} × {a} = {c}平方公分。", "周長 = (長 + 寬) × 2 = ({b} + {a}) × 2 = {p}公尺。"]),
    "ru": (["Найди площадь прямоугольника {a} см на {b} см.", "Комната {a} м на {b} м. Чему равен её периметр?"],
           ["Площадь = ширина × длина = {a} × {b} = {c} см².", "Периметр = (ширина + длина) × 2 = ({a} + {b}) × 2 = {p} м."]),
    "es": (["¿Cuál es el área de un rectángulo de {a} cm por {b} cm?", "Una habitación mide {a} m por {b} m. ¿Cuál es su perímetro?"],
           ["Área = ancho × largo = {a} × {b} = {c} centímetros cuadrados.", "Perímetro = (ancho + largo) × 2 = ({a} + {b}) × 2 = {p} metros."]),
    "pt": (["Qual é a área de um retângulo de {a} cm por {b} cm?", "Um quarto mede {a} m por {b} m. Qual é o perímetro?"],
           ["Área = largura × comprimento = {a} × {b} = {c} centímetros quadrados.", "Perímetro = (largura + comprimento) × 2 = ({a} + {b}) × 2 = {p} metros."]),
}
T["order"] = {
    "ko": (["{a} + {b} × {d}는 얼마야?", "{a} - {b} × {d}를 계산해 줘.", "({a} + {b}) × {d}는?"],
           ["곱셈을 먼저 해. {b} × {d} = {e}, 그다음 {a} + {e} = {c}.", "곱셈이 먼저야. {b} × {d} = {e}, 그다음 {a} - {e} = {c}.",
            "괄호 안을 먼저 계산해. {a} + {b} = {f}, 그다음 {f} × {d} = {c}."]),
    "en": (["What is {a} + {b} × {d}?", "Calculate {a} - {b} × {d}.", "What is ({a} + {b}) × {d}?"],
           ["Multiplication comes first: {b} × {d} = {e}, then {a} + {e} = {c}.", "Multiply first: {b} × {d} = {e}, then {a} - {e} = {c}.",
            "Brackets first: {a} + {b} = {f}, then {f} × {d} = {c}."]),
    "ja": (["{a} + {b} × {d} はいくつ？", "({a} + {b}) × {d} は？"],
           ["かけ算が先です。{b} × {d} = {e}、それから {a} + {e} = {c}。", "かっこの中が先です。{a} + {b} = {f}、それから {f} × {d} = {c}。"]),
    "zh-Hans": (["{a} + {b} × {d} 等于多少？", "({a} + {b}) × {d} 等于多少？"],
                ["先算乘法：{b} × {d} = {e}，再算 {a} + {e} = {c}。", "先算括号里的：{a} + {b} = {f}，再算 {f} × {d} = {c}。"]),
    "zh-Hant": (["{a} + {b} × {d} 等於多少？", "({a} + {b}) × {d} 等於多少？"],
                ["先算乘法：{b} × {d} = {e}，再算 {a} + {e} = {c}。", "先算括號裡的：{a} + {b} = {f}，再算 {f} × {d} = {c}。"]),
    "ru": (["Сколько будет {a} + {b} × {d}?", "Сколько будет ({a} + {b}) × {d}?"],
           ["Сначала умножение: {b} × {d} = {e}, потом {a} + {e} = {c}.", "Сначала скобки: {a} + {b} = {f}, потом {f} × {d} = {c}."]),
    "es": (["¿Cuánto es {a} + {b} × {d}?", "¿Cuánto es ({a} + {b}) × {d}?"],
           ["Primero la multiplicación: {b} × {d} = {e}, y luego {a} + {e} = {c}.", "Primero el paréntesis: {a} + {b} = {f}, y luego {f} × {d} = {c}."]),
    "pt": (["Quanto é {a} + {b} × {d}?", "Quanto é ({a} + {b}) × {d}?"],
           ["Primeiro a multiplicação: {b} × {d} = {e}, depois {a} + {e} = {c}.", "Primeiro os parênteses: {a} + {b} = {f}, depois {f} × {d} = {c}."]),
}
RU_GEN = {"Аня": "Ани", "Миша": "Миши", "Катя": "Кати", "Саша": "Саши", "Оля": "Оли", "Дима": "Димы", "Маша": "Маши",
          "Ваня": "Вани"}


def _values(kind, rng, lang):
    if kind == "add":
        a, b = rng.randint(2, 40), rng.randint(2, 30)
        return {"a": a, "b": b, "c": a + b}
    if kind == "sub":
        a = rng.randint(6, 50)
        b = rng.randint(1, a - 2)
        return {"a": a, "b": b, "c": a - b}
    if kind == "mul":
        a, b = rng.randint(2, 9), rng.randint(2, 12)
        return {"a": a, "b": b, "c": a * b}
    if kind == "div":
        b, c = rng.randint(2, 8), rng.randint(2, 12)
        return {"a": b * c, "b": b, "c": c}
    if kind == "change":
        m, step, lo, hi = MONEY[lang]
        p = rng.randrange(lo, hi + 1, step) if step > 1 else rng.randint(max(2,lo), hi)
        k = rng.randint(2, 6)
        cost = p * k
        unit_bill = {"ko": 1000, "ja": 1000, "en": 10, "es": 10, "pt": 10, "zh-Hans": 10, "zh-Hant": 10, "ru": 100}[lang]
        pay = ((cost // unit_bill) + 1 + rng.randint(0, 1)) * unit_bill
        return {"p": p, "k": k, "cost": cost, "pay": pay, "c": pay - cost, "m": m}
    if kind == "percent":
        a = rng.choice([10, 20, 25, 30, 50])
        b = rng.choice([20, 40, 60, 80, 100, 120, 200, 400, 1000])
        if (a * b) % 100:
            b = 100 * rng.randint(1, 9)
        d = a * b // 100
        return {"a": a, "b": b, "d": d, "c": b - d, "pc": d}
    if kind == "average":
        c = rng.randint(55, 95)
        s1 = c + rng.randint(-8, 8)
        s2 = c + rng.randint(-8, 8)
        s3 = 3 * c - s1 - s2
        if not 0 <= s3 <= 100:
            s1 = s2 = s3 = c
        return {"s1": s1, "s2": s2, "s3": s3, "tot": s1 + s2 + s3, "c": c}
    if kind == "clock":
        h, mi = rng.randint(1, 10), rng.choice([0, 10, 15, 20, 30, 40, 45, 50])
        d = rng.choice([25, 35, 40, 50, 70, 85, 90, 100, 110, 120])
        tot = h * 60 + mi + d
        return {"h": h, "mi": mi, "mi2": f"{mi:02d}", "d": d, "h2": tot // 60, "m2": tot % 60, "m22": f"{tot % 60:02d}"}
    if kind == "units":
        t = rng.randint(61, 299)
        return {"a": rng.randint(2, 15), "c": None, "t": t, "hh": t // 60, "mm": t % 60, "kg": rng.randint(2, 9)}
    if kind == "equation":
        a, c = rng.randint(2, 12), rng.randint(2, 15)
        return {"a": a, "c": c, "b": None}
    if kind == "rect":
        a, b = rng.randint(2, 12), rng.randint(3, 15)
        return {"a": a, "b": b, "c": a * b, "p": (a + b) * 2}
    if kind == "order":
        a, b, d = rng.randint(2, 20), rng.randint(2, 9), rng.randint(2, 9)
        return {"a": a, "b": b, "d": d, "e": b * d, "f": a + b}
    raise KeyError(kind)


def make_math(lang, rng):
    kind = rng.choice(list(T))
    qs, work = T[kind][lang]
    v = _values(kind, rng, lang)
    qi = rng.randrange(len(qs))
    item = rng.choice(ITEMS)
    name = rng.choice(NAMES[lang])
    w = work[qi] if isinstance(work, list) else work
    q = qs[qi]
    if kind == "units":
        v["c"] = v["a"] * 100
        v["g"] = v["kg"] * 1000
    if kind == "equation":
        if qi == 0:
            v["b"] = v["a"] + v["c"]
        else:
            v["b"] = v["a"] * v["c"]
    if kind == "order":
        v["c"] = v["f"] * v["d"] if qi == len(qs) - 1 else (v["a"] - v["e"] if " - " in q else v["a"] + v["e"])
        if v["c"] < 0:  # keep answers non-negative for young learners: swap to the plus form
            q, w, v["c"] = qs[0], work[0], v["a"] + v["e"]
    if kind == "percent":
        if qi == 0:
            v["c"] = v["pc"]
            v["x"] = ""
        v.setdefault("m", MONEY[lang][0])
    fields = dict(v)
    fields.update(n=name, it=noun(lang, item), it1=noun(lang, item, plural=False), u=unit(lang, item),
                  pt="점" if lang == "ko" else "")
    if "a" in v and v["a"] is not None:
        fields["qa"] = qty(lang, v["a"], item)
    if "b" in v and v["b"] is not None:
        fields["qb"] = qty(lang, v["b"], item)
    if "c" in v and isinstance(v["c"], int):
        fields["qc"] = qty(lang, v["c"], item)
    if lang == "ru":
        fields["n_gen"] = RU_GEN.get(name, name)
    fields.setdefault("m", MONEY[lang][0])
    fields.setdefault("x", "")
    question = q.format(**fields)
    answer = w.format(**fields)
    if lang == "es" and kind in {"add","sub","mul","div","change"} and fields["it1"] in {"manzana", "galleta", "canica", "mandarina", "pegatina", "flor"}:
        question = question.replace("Cuántos", "Cuántas").replace("cuántos", "cuántas").replace("Un ", "Una ")
    if lang == "pt" and kind in {"add","sub","mul","div","change"} and fields["it1"] in {"maçã", "bolinha de gude", "tangerina", "flor"}:
        question = question.replace("Quantos", "Quantas").replace("quantos", "quantas")
        if kind == "change":
            question = question.replace("Um ", "Uma ")
    if lang == "ko":
        question = _ko_particles(question)
        answer = _ko_particles(answer)
    return kind, question, answer


def _ko_particles(s):
    """Templates write 을/를-style particles as the batchim-less form after a
    placeholder; fix them for the actual word ("사과 3개를", "민지는")."""
    import re
    def fix(m):
        word, p = m.group(1), m.group(2)
        pair = {"는": "은/는", "가": "이/가", "를": "을/를", "와": "과/와", "로": "으로/로"}[p]
        return josa(word, pair)
    # a name or a counted noun directly followed by a particle
    s = re.sub(r"([가-힣A-Za-z0-9]+)(는|가|를|와|로)(?=[\s.,?!]|$)", fix, s)
    # copula after a counted number: "3권야" -> "3권이야", "85점야" -> "85점이야"
    return re.sub(r"((?:\d+|몇 )[가-힣]*)(?<!이)야(?=[\s.,?!]|$)", lambda m: iya(m.group(1)), s)


def gen_math(lang, n, rng):
    out = []
    for _ in range(n):
        kind, q, a = make_math(lang, rng)
        out.append(record(lang, "math", [("user", q), ("assistant", a)], f"math:{kind}", rng, cat_rate=0.5,
                          computed=True))
    return out

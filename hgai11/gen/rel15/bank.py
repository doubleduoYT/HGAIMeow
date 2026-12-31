"""REL-15 banks: copy-curriculum values and phrases, tone requests that come with a task, and the honest reply
when a value was never said (or is no longer in the prompt the runtime builds)."""
from __future__ import annotations

import random

from ..rel14 import bank as B14
from ..rel14.bank import L, row

# ---------------------------------------------------------------- string values (codes, passwords, tags)
CODE_C = "ABCDEFGHJKLMNPQRSTUVWXYZ"
CODE_D = "23456789"


def code(lang: str, rng: random.Random) -> str:
    """A short code never seen before: "K7Q-24", "mz83t", "TX905". Letters that look alike (I/1, O/0) are left out."""
    k = rng.random()
    if k < 0.4:
        return "".join(rng.choice(CODE_C) for _ in range(rng.choice((2, 3)))) + "-" + "".join(rng.choice(CODE_D) for _ in range(rng.choice((2, 3))))
    if k < 0.7:
        s = [rng.choice(CODE_C.lower() + CODE_D) for _ in range(rng.choice((4, 5)))]
        if not any(c.isdigit() for c in s):
            s[rng.randrange(len(s))] = rng.choice(CODE_D)
        return "".join(s)
    return "".join(rng.choice(CODE_C) for _ in range(2)) + "".join(rng.choice(CODE_D) for _ in range(rng.choice((3, 4))))


KINDS = dict(B14.KINDS)
KINDS["string"] = dict(
    S=[row("와이파이 비밀번호는 {x:이야/야}", "The Wi-Fi password is {x}", "Wi-Fiのパスワードは{x}だよ", "Wi-Fi密码是{x}", "Wi-Fi密碼是{x}",
           "Пароль от Wi-Fi — {x}", "La contraseña del wifi es {x}", "A senha do wi-fi é {x}"),
       row("할인 쿠폰 코드는 {x:이래/래}", "The discount code is {x}", "割引クーポンのコードは{x}だって", "优惠码是{x}", "優惠碼是{x}",
           "Промокод на скидку — {x}", "El código de descuento es {x}", "O código de desconto é {x}")],
    Q=[row("아까 말한 코드 뭐였지?", "What was the code I told you?", "さっきのコード、何だっけ？", "刚才说的码是什么来着？", "剛才說的碼是什麼來著？",
           "Какой код я тебе сказал?", "¿Cuál era el código que te dije?", "Qual era o código que eu te disse?"),
       row("내가 말한 비밀번호 그대로 다시 알려 줘", "Tell me the password I gave you, exactly", "わたしが言ったパスワード、そのまま教えて",
           "把我说的密码原样告诉我", "把我說的密碼原樣告訴我", "Повтори пароль, который я сказал, точно", "Repíteme la contraseña exacta que te di",
           "Repete a senha exata que eu te passei")],
    A=[row("{x:이라고/라고} 했어.", "You said {x}.", "{x}って言っていたよ。", "你说是{x}。", "你說是{x}。", "Ты сказал: {x}.", "Dijiste {x}.", "Você disse {x}."),
       row("{x}! 그대로 적어 둘게.", "{x}, exactly as you wrote it.", "{x}だよ。そのままね。", "是{x}，一字不差。", "是{x}，一字不差。",
           "{x} — точно как ты написал.", "{x}, tal cual.", "{x}, exatamente assim.")])
VALUE = dict(B14.VALUE, string=code)

# a question about a kind the user never mentioned (or that the runtime no longer shows): say so, ask again
NOT_SAID = row("그건 아직 들은 적이 없는 것 같아. 알려 주면 기억해 둘게.;음, 그 얘기는 못 들었어. 다시 한 번 말해 줄래?",
               "I don't think you've told me that yet. Tell me and I'll remember.;Hmm, I didn't hear that one. Could you tell me again?",
               "それはまだ聞いていないと思う。教えてくれたら覚えておくね。;うーん、その話は聞いていないよ。もう一度教えてくれる？",
               "你好像还没告诉过我这个。告诉我的话我会记住。;嗯，这个我没听你说过。能再说一遍吗？",
               "你好像還沒告訴過我這個。告訴我的話我會記住。;嗯，這個我沒聽你說過。能再說一遍嗎？",
               "Кажется, ты мне этого ещё не говорил. Скажи, и я запомню.;Хм, этого я не слышал. Повторишь?",
               "Creo que todavía no me lo has dicho. Dímelo y lo recordaré.;Mmm, eso no lo oí. ¿Me lo repites?",
               "Acho que você ainda não me contou isso. Me conta que eu guardo.;Hmm, isso eu não ouvi. Pode repetir?")

# "repeat it" for the same-turn warm-up stage
SAME_TURN = row("{s}. 방금 말한 거 다시 말해 볼래?", "{s}. Can you repeat that back to me?", "{s}。今言ったこと、繰り返してみて",
                "{s}。把我刚说的重复一遍", "{s}。把我剛說的重複一遍", "{s}. Повтори, что я сейчас сказал",
                "{s}. ¿Me lo repites?", "{s}. Pode repetir o que eu disse?")

# tone requests that come with a task: the reply does the task in the new tone, without a separate acknowledgement
TONE_WITH_TASK = {
    "plain": row("고양이 말투 빼고 평범하게 말해 줘. {q};이제부터 냥 붙이지 말고 대답해. {q};장난스러운 말투 없이 알려 줘. {q}",
                 "No cat talk from now on, please. {q};Answer plainly, no meows. {q};Drop the cat voice and tell me: {q}",
                 "猫の口調はやめて普通に話して。{q};これからは「にゃ」なしで答えて。{q}",
                 "别用猫咪口吻了，正常说话。{q};从现在起不要加喵。{q}", "別用貓咪口吻了，正常說話。{q};從現在起不要加喵。{q}",
                 "Говори обычно, без кошачьего стиля. {q};Без «мяу», пожалуйста. {q}",
                 "Habla normal, sin maullidos. {q};Sin «miau», por favor. {q}", "Fale normal, sem miados. {q};Sem «miau», por favor. {q}"),
    "formal": row("지금부터 존댓말로 정중하게 답해 주세요. {q};격식 있는 말투로 부탁드립니다. {q}",
                  "Please answer formally from now on. {q};In a polite, formal tone, please: {q}",
                  "ここからは丁寧語でお願いします。{q}", "请用正式的语气回答。{q}", "請用正式的語氣回答。{q}",
                  "Отвечайте, пожалуйста, официально. {q}", "Respóndame con formalidad, por favor. {q}", "Responda formalmente, por favor. {q}"),
    "cat": row("다시 고양이 말투로 해 줘! {q};냥체로 돌아와 줘. {q}", "Cat voice again, please! {q};Go back to talking like a cat. {q}",
               "また猫の口調でお願い！{q}", "恢复猫咪口吻吧！{q}", "恢復貓咪口吻吧！{q}", "Снова говори как кошка! {q}",
               "¡Vuelve a hablar como gata! {q}", "Volte a falar como gata! {q}"),
}
# follow-up turns that do not mention the tone again ("그럼", "and")
FOLLOW = row("그럼 {q}", "And {q}", "じゃあ、{q}", "那{q}", "那{q}", "А {q}", "¿Y {q}", "E {q}")

__all__ = ["L", "row", "code", "KINDS", "VALUE", "NOT_SAID", "SAME_TURN", "TONE_WITH_TASK", "FOLLOW"]

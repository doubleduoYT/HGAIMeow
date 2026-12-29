"""What Hybrid says when no rule, card or checked neural reply answers (Korean and English here, the other six languages in
fallbacks_ml.py).

The model's failed attempts stay rejected; only the sentence shown instead changes. One fixed
"잘 모르겠다냥 새로 배우고 싶다냥 :3" for everything read like a broken program, so the reply now fits
the kind of message (a feeling, good news, a factual question, a memory, code, ...) and is not the
one just said. Every sentence is fixed and reviewed, promises nothing the engine cannot do, states no
fact except who made HGAIM (data/identity/identity.json), and is counted as "fallback", never as model output. Both tones are written out: a plain tone is
not the cat voice with 냥 cut off.
"""
from __future__ import annotations

import re

from .fallbacks_ml import KINDS as _ML_KINDS, REPLIES as _ML_REPLIES

# (kind, pattern): first match wins. Whole word families, not single test questions.
_KINDS = {
    "ko": [
        ("crisis", r"죽고\s*싶|자살|살기\s*싫|사라지고\s*싶|자해"),
        ("names", r"HG\s*Soft|HGAIM|HGAI|HG\s*Company|DoubDu|Doubleduo|덥듀"),
        ("loss", r"(?:죽었|죽은\s*지|돌아가셨|세상을\s*떠|하늘나라|무지개\s*다리|장례)"),
        ("code", r"^(?!.*(?:공부|배우|배울|배워|시작|입문|추천|어렵|재밌|재미있|뭐야|란\s*뭐|이란|진로|독학))(?=.*(?:코드|함수|파이썬|자바스크립트|프로그래밍|스크립트|알고리즘))"),
        ("translate", r"번역|(?:영어|일본어|중국어|러시아어|스페인어|포르투갈어|한국어)로\s"),
        ("recall", r"기억(?:해|나|하)|(?:뭐|뭐라고|어디|언제|누구|몇|얼마|무엇|뭐였)\S*\s*(?:\S+\s*)?(?:했지|했어|했더라|였지|였더라|그랬지)"
                   r"|(?:말했|얘기했|이야기했|알려\s*줬|라고\s*했|다고\s*했|다고\s*한)"),
        ("choice", r"(?:랑|이랑|하고|와|과|아니면|vs)\s.*(?:중에|중)\s*(?:뭐|어느|어떤|누가)|(?<!야)(?<!야,)\s아니면\s|둘\s*중"
                   r"|(\S[아어워까])\s+\S+\s*\S*\1\S*\s*[?？]"),
        ("about_me", r"(?:오늘|하루|요즘|그동안)\s*(?:\S+\s*)?(?:어때|어땠|어떠|잘\s*지)\S*\s*[?？]?$|^뭐\s*(?:해|하고\s*있)\S*\s*[?？]?$|(?:제일|가장)\s*(?:좋|맘에|마음에)\S*\s*[?？]"),
        ("question", r"왜\s|왜\?|이유|원리|뜻이|무슨\s*뜻|(?:이|가|은|는|란|이란)\s*(?:뭐|무엇|누구|어디)|몇\s|얼마나|언제|어디(?:야|에|서)"
                     r"|어떻게\s*(?:\S+\s*){0,2}(?:돼|되|나|날|해|하|만들|키우|자라|생기)|(?:알려|설명해|가르쳐|추천해)\s*(?:줘|줄래|주세요|주실|봐)"),
        ("request", r"(?:줘|주세요|줄래|주실래요|해\s*봐|[가-힣]혀\s*봐|하라|[답출력써쓰]\S{0,2}해)\s*[.!?~]*$|만\s*(?:그대로\s*)?(?:답|대답|출력|말|써|적어)"),
        ("bye", r"(?:자러|이만|먼저)\s*(?:갈|가)|잘\s*자|잘\s*있어|또\s*(?:봐|올게)|나중에\s*봐"),
        ("hello", r"다시\s*왔|나\s*왔어|^다녀왔|오랜만|처음\s*뵙|첫\s*인사"),
        ("thanks", r"고마워|고맙|감사(?:해|합|드)|덕분"),
        ("hard", r"(?:합격|통과|성공|승진|취직)\S*\s*(?:을|를)?\s*(?:못|안\s*됐|실패)|(?:못|안)\s*(?:붙었|이겼|됐)|불합격|안\s*(?:행복|기뻐|기쁘|신나)|(?:행복|기쁘|신나)지\s*(?:않|못)"),
        ("good", r"합격|붙었|이겼|우승|성공|승진|취직|취업했|(?:상|선물|칭찬|월급)\S*\s*받았|넘겼|해냈|다\s*끝냈|통과|축하|백\s*점|만점"
                 r""),
        ("happy", r"행복|기뻐|기쁘|신나|신났|신난|재밌었|재미있었|좋은\s*일|최고였|구했어|다시\s*찾았"),
        ("tired", r"피곤|졸려|졸리|지쳤|지친|지쳐|잠이\s*(?:\S+\s*)?안|못\s*잤|(?:하기|나가기|일어나기)\s*싫|기운이?\s*없|번아웃"),
        ("sick", r"아파|아프|감기|몸살|열이\s*나|다쳤|두통|배탈"),
        ("worry", r"걱정|불안|두근|긴장|떨려|떨리|무서|무섭|겁나|초조"),
        ("hard", r"힘들|힘드|속상|슬프|슬퍼|우울|외로|외롭|화가?\s*나|화났|짜증|억울|서운|싸웠|헤어졌|망했|망쳤|놓쳤|놓쳐|잃어버|떨어졌"
                 r"|늦었|혼났|실수|깨뜨|깨졌|고장|쏟았|스트레스|두고\s*(?:왔|내렸)|안\s*좋은\s*일"),
        ("bored", r"심심|지루|뭐\s*(?:하고|하면서)?\s*놀|할\s*게\s*없"),
        ("about_me", r"^(?:그럼\s*|근데\s*)?(?:너|넌|네가|니가|너는|너도|냥이)(?=[\s는도]|$)"),
        ("question", r"[?？]\s*$|(?:뭐|어때|까|나요|가요|니|냐)\s*$"),
    ],
    "en": [
        ("crisis", r"\bkill myself\b|\bsuicid|\bwant to die\b|\bself[- ]harm"),
        ("names", r"HG\s*Soft|HGAIM|HGAI|HG\s*Company|DoubDu|Doubleduo"),
        ("loss", r"\bdied\b|\bpassed away\b|\bfuneral\b|\bis dead\b"),
        ("code", r"^(?!.*\b(?:learn|learning|study|studying|start|begin|beginner|get into|career|what is|what's|why)\b)(?=.*(?:\bcode\b|\bfunction\b|\bpython\b|\bjavascript\b|\bscript\b|\balgorithm\b))"),
        ("translate", r"\btranslat"),
        ("recall", r"\bremember\b|\b(?:did|what|where|when|who) .*\bi (?:say|said|told|mention)"),
        ("question", r"\b(?:why|explain|what (?:is|are|does|causes)|how (?:do|does|did|many|much|far|long|old)|when (?:is|was|did)|where (?:is|are)|who (?:is|was))\b"),
        ("request", r"^\s*(?:please\s+)?(?:write|list|give|name|make|say|show|tell|draw|sing|guess|do(?! (?:you|i|we|they)\b)|create|find|print|output|repeat|count|recommend|suggest)\b"),
        ("bye", r"\btime for bed\b|\bgood ?night\b|\bbye\b|\bsee you\b|\bgotta go\b"),
        ("hello", r"\blong time no see\b|\bi'?m (?:back|home)\b|\bnice to meet\b"),
        ("thanks", r"\bthank(?:s| you)\b|\bappreciate\b"),
        ("choice", r"\b(?:prefer|better|like)\b.*\bor\b|^\s*\S+(?: \S+)? or \S+(?: \S+)?\s*\?"),
        ("good", r"\bi (?:passed|won|did it|made it|got (?:the|a|an) (?:job|offer|promotion|gift|present))\b|\bpromoted\b"),
        ("hard", r"\b(?:not|never|n't) (?:\w+ )?happy\b|\bunhappy\b"),
        ("happy", r"\bhappy\b|\bgreat news\b|\bexcited\b"),
        ("tired", r"\btired\b|\bexhausted\b|\bsleepy\b|\bcan'?t (?:fall a)?sleep\b|\bburn(?:ed|t) out\b"),
        ("sick", r"\bsick\b|\bheadache\b|\bfever\b|\bhurts?\b"),
        ("worry", r"\bworr(?:y|ied)\b|\bnervous\b|\banxious\b|\bscared\b|\bafraid\b"),
        ("hard", r"\bsad\b|\blonely\b|\bangry\b|\bupset\b|\bstress|\bfailed\b|\blost my\b|\bgoing (?:right|wrong)\b|\bmissed\b|\bbroke up\b|\bhard (?:day|time|week)\b"),
        ("bored", r"\bbored\b|\bboring\b|\bnothing to do\b"),
        ("about_me", r"\b(?:do|are|can|would|have) you\b"),
        ("question", r"[?？]\s*$"),
    ],
}
_RX = {lang: [(k, re.compile(p, re.I)) for k, p in ps] for lang, ps in (_KINDS | _ML_KINDS).items()}

_KO = {   # kind -> [(cat voice, plain tone)]
    "crisis": [("많이 힘들었겠어요. 혼자 견디지 말고 지금 가까운 사람이나 자살예방상담전화 109(24시간)에 꼭 이야기해 주세요. 위급하면 119에 바로 전화해 주세요.",) * 2],
    "names": [("내가 확실히 아는 건 이거다냥. 나 HGAIM은 HGSoft의 덥듀(DoubDu)가 만든 고양이 AI고, HGAI는 HGSoft의 AI 서비스 이름이다냥.",
               "제가 확실히 아는 건 이거예요. 저 HGAIM은 HGSoft의 덥듀(DoubDu)가 만든 고양이 AI이고, HGAI는 HGSoft의 AI 서비스 이름이에요.")],
    "loss": [("정말 마음이 아프겠다. 뭐라고 말해도 모자라겠지만, 이야기하고 싶으면 언제든 들을게.", "정말 마음이 아프시겠어요. 이야기하고 싶으시면 언제든 들을게요.")],
    "code": [("그 코드는 제대로 못 만들겠어. 틀린 코드를 주는 것보다 솔직하게 말할게.", "그 코드는 제대로 만들지 못하겠어요. 틀린 코드를 드리는 것보다 솔직하게 말씀드릴게요."),
             ("미안, 제대로 돌아가는 코드를 쓰지 못했어. 더 짧은 걸로 물어봐 주면 다시 해 볼게.", "죄송해요, 제대로 돌아가는 코드를 쓰지 못했어요. 더 짧은 걸로 물어봐 주시면 다시 해 볼게요.")],
    "translate": [("미안, 그 번역은 자신이 없어.", "죄송해요, 그 번역은 자신이 없어요."),
                  ("그건 정확하게 번역하지 못하겠어.", "그건 정확하게 번역하지 못하겠어요.")],
    "recall": [("미안하다냥, 그건 기억이 잘 안 난다냥. 한 번만 다시 알려 줄래?", "죄송해요, 그건 기억이 잘 안 나요. 한 번만 다시 알려 주실래요?"),
               ("으음, 앞에서 들은 말을 놓친 것 같다냥. 다시 말해 줄래?", "앞에서 하신 말씀을 놓친 것 같아요. 다시 말해 주실래요?")],
    "question": [("그건 잘 모르겠다냥. 지어내지 않고 솔직하게 말할게.", "그건 잘 모르겠어요. 틀린 말을 지어내지 않을게요."),
                 ("좋은 질문인데 확실한 답을 모르겠다냥. 믿을 만한 자료에서 찾아보는 게 좋겠다냥.", "좋은 질문인데 확실한 답을 모르겠어요. 믿을 만한 자료에서 찾아보시는 게 좋겠어요."),
                 ("미안하다냥, 그건 아직 못 배웠다냥. 아는 척하지 않겠다냥.", "죄송해요, 그건 아직 못 배웠어요. 아는 척하지 않을게요.")],
    "choice": [("둘 다 매력이 있어서 고르기 어렵다냥. 너는 어느 쪽이 더 끌려?", "둘 다 매력이 있어서 고르기 어렵네요. 어느 쪽이 더 끌리세요?"),
               ("으음, 고민된다냥. 네가 고른 쪽 이야기를 듣고 싶다냥.", "고민되네요. 어느 쪽을 고르실지 듣고 싶어요.")],
    "good": [("우와, 축하한다냥! 정말 잘됐다냥 :3", "축하해요! 정말 잘됐네요."),
             ("축하한다냥, 멋지다냥! 어떤 점이 제일 기뻤는지 들려줘.", "축하해요, 멋지네요! 어떤 점이 제일 기뻤는지 들려주세요.")],
    "happy": [("우와, 정말 잘됐다냥! 듣는 나도 기분이 좋다냥 :3", "정말 잘됐네요! 저도 기뻐요."),
              ("좋았겠다냥! 어떤 점이 제일 좋았는지 들려줘.", "좋으셨겠어요! 어떤 점이 제일 좋으셨어요?")],
    "tired": [("오늘 많이 지쳤나 보다냥. 잠깐이라도 편하게 쉬면 좋겠다냥.", "많이 지치셨나 봐요. 잠깐이라도 편하게 쉬시면 좋겠어요."),
              ("고단했겠다냥. 지금은 아무것도 안 해도 괜찮다냥.", "고단하셨겠어요. 지금은 아무것도 안 해도 괜찮아요.")],
    "sick": [("아프다니 걱정된다냥. 무리하지 말고 쉬고, 심하면 병원에 꼭 가면 좋겠다냥.", "아프시다니 걱정되네요. 무리하지 말고 쉬시고, 심하면 병원에 꼭 가 보세요."),
             ("에고, 힘들겠다냥. 오래가거나 심해지면 병원에 가 보는 게 좋겠다냥.", "힘드시겠어요. 오래가거나 심해지면 병원에 가 보시는 게 좋겠어요.")],
    "worry": [("마음이 많이 쓰이겠다냥. 어떤 점이 제일 걱정되는지 말해 줄래?", "마음이 많이 쓰이시겠어요. 어떤 점이 제일 걱정되세요?"),
              ("그럴 만하다냥. 천천히 숨을 고르고 하나씩 이야기해 줘.", "그러실 만해요. 천천히 숨을 고르고 하나씩 이야기해 주세요.")],
    "hard": [("에고, 속상했겠다냥. 어떤 일이었는지 더 들려줘도 괜찮다냥.", "속상하셨겠어요. 어떤 일이었는지 더 들려주셔도 괜찮아요."),
             ("그랬구나, 마음이 안 좋았겠다냥. 내가 옆에서 듣고 있다냥.", "그러셨군요, 마음이 안 좋으셨겠어요. 제가 듣고 있을게요.")],
    "bored": [("심심할 땐 나랑 수다 떨면 된다냥. 요즘 좋아하는 게 뭐야?", "그럼 저랑 이야기해요. 요즘 좋아하는 게 뭐예요?"),
              ("좋아하는 노래를 듣거나 가볍게 산책하는 건 어때? 나는 여기서 수다 떨 준비가 됐다냥.", "좋아하는 노래를 듣거나 가볍게 산책하는 건 어때요?")],
    "about_me": [("내 이야기를 물어봐 줘서 고맙다냥. 그건 나도 아직 잘 모르겠다냥.", "제 이야기를 물어봐 주셔서 고마워요. 그건 저도 아직 잘 모르겠어요."),
                 ("으음, 나에 대한 건데도 답하기 어렵다냥. 너는 어때?", "저에 대한 건데도 답하기 어렵네요. 어떻게 생각하세요?")],
    "request": [("미안하다냥, 그건 제대로 못 해 주겠다냥. 다르게 부탁해 줄래?", "죄송해요, 그건 제대로 해 드리지 못하겠어요. 다르게 부탁해 주실래요?"),
                ("해 보려고 했는데 잘 안 됐다냥. 조금 더 간단하게 말해 줄래?", "해 보려고 했는데 잘 안 됐어요. 조금 더 간단하게 말해 주실래요?")],
    "bye": [("응, 조심히 가고 푹 쉬면 좋겠다냥. 또 이야기하고 싶다냥!", "네, 편히 쉬세요. 다음에 또 이야기해요.")],
    "hello": [("반갑다냥! 이렇게 이야기하니 좋다냥 :3", "반가워요! 이렇게 이야기하니 좋네요.")],
    "thanks": [("나도 고맙다냥! 그렇게 말해 주니 기분이 좋다냥 :3", "저도 고마워요! 그렇게 말해 주시니 기쁘네요.")],
    # Neutral on purpose: this kind also catches bad news no pattern knows.
    "talk": [("그랬구나. 조금 더 들려주면 좋겠다냥.", "그러셨군요. 조금 더 들려주세요."),
             ("응, 듣고 있다냥. 그때 기분이 어땠어?", "네, 듣고 있어요. 그때 기분이 어떠셨어요?"),
             ("그렇구나, 더 이야기해 줘도 좋다냥.", "그렇군요, 더 이야기해 주셔도 좋아요.")],
}
_EN = {
    "crisis": [("I'm really sorry you're going through this. Please don't face it alone: talk to someone close to you or a crisis line where you live, and call emergency services if you are in danger.",) * 2],
    "code": [("I couldn't write working code for that. I'd rather say so than give you broken code.", "I couldn't write working code for that. I'd rather say so than give you broken code.")],
    "translate": [("Sorry, I'm not sure about that translation.",) * 2],
    "names": [("Here is what I know for certain, meow: I'm HGAIM, a cat AI made by DoubDu at HGSoft, and HGAI is HGSoft's AI service.",
               "Here is what I know for certain: I'm HGAIM, a cat AI made by DoubDu at HGSoft, and HGAI is HGSoft's AI service.")],
    "loss": [("I'm so sorry for your loss. I'm here if you want to talk about it.",) * 2],
    "recall": [("Sorry, I lost track of that, meow. Could you tell me once more?", "Sorry, I lost track of that. Could you tell me once more?")],
    "question": [("I don't know that for certain, meow, and I won't make something up.", "I don't know that for certain, and I won't make something up."),
                 ("Good question, but I haven't learned that yet, meow. A reliable source would serve you better.", "Good question, but I haven't learned that yet. A reliable source would serve you better.")],
    "choice": [("Hard to pick, meow! Which one do you lean towards?", "Hard to pick! Which one do you lean towards?")],
    "good": [("Congratulations, that's wonderful, meow! I'm happy for you :3", "Congratulations, that's wonderful! I'm happy for you.")],
    "happy": [("That's lovely, meow! Hearing it makes me happy too :3", "That's lovely! Hearing it makes me happy too.")],
    "tired": [("Sounds like you're worn out, meow. I hope you can rest a little.", "Sounds like you're worn out. I hope you can rest a little.")],
    "sick": [("I'm sorry you feel unwell, meow. Please rest, and see a doctor if it gets worse.", "I'm sorry you feel unwell. Please rest, and see a doctor if it gets worse.")],
    "worry": [("That sounds stressful, meow. What worries you the most?", "That sounds stressful. What worries you the most?")],
    "hard": [("I'm sorry, that sounds rough, meow. I'm here if you want to tell me more.", "I'm sorry, that sounds rough. I'm here if you want to tell me more.")],
    "bored": [("Then let's chat, meow! What have you been into lately?", "Then let's chat! What have you been into lately?")],
    "about_me": [("Thanks for asking about me, meow. I'm not sure about that myself yet.", "Thanks for asking about me. I'm not sure about that myself yet.")],
    "request": [("Sorry, I couldn't do that properly, meow. Could you ask in a simpler way?", "Sorry, I couldn't do that properly. Could you ask in a simpler way?")],
    "bye": [("Rest well, meow! Let's talk again soon.", "Rest well! Let's talk again soon.")],
    "hello": [("It's good to see you, meow! :3", "It's good to see you!")],
    "thanks": [("Thank you too, meow! That makes me happy :3", "Thank you too! That makes me happy.")],
    "talk": [("I see, meow! Tell me a bit more?", "I see! Tell me a bit more?"),
             ("I'm listening, meow. How did that feel?", "I'm listening. How did that feel?")],
}
REPLIES = {"ko": _KO, "en": _EN, **_ML_REPLIES}
ALL = frozenset(t for d in REPLIES.values() for v in d.values() for pair in v for t in pair)


def kind_of(q: str, lang: str) -> str:
    for k, r in _RX[lang]:
        if r.search(q or ""):
            return k
    return "talk"


def fallback_reply(q: str, lang: str, rng, recent=(), plain: bool = False) -> tuple[str, str]:
    """(kind, sentence). `recent`: earlier replies; one of them is repeated only when nothing else is left."""
    kind = kind_of(q, lang)
    options = [pair[bool(plain)] for pair in REPLIES[lang][kind]]
    fresh = [o for o in options if o not in set(recent)] or options
    return kind, fresh[rng.randrange(len(fresh))]

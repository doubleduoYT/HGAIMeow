"""Requests that switch the cat style off: exact output (a number only, JSON only, code only,
a translation) and a plain tone the user asked for ("앞으로는 고양이 말투 말고 평범하게").

Hybrid applies them to its own rule, card and fallback text (decat); Guarded only to its own
abstention message. Raw and Guarded never rewrite the model's reply: whether the model follows
such a request is measured, not hidden.
"""
from __future__ import annotations

import re

_EXACT = {
    "number": r"숫자(?:로|만)\s*(?:만\s*)?(?:답|대답|출력|말해)|숫자만|숫자\s*하나만|결과\s*(?:값|숫자)?\s*만\s*(?:줘|알려|말해|써|출력)|답만\s*숫자|\bonly the number\b|\bjust the number\b|"
              r"\bnumber only\b|\banswer with (?:a|the|only the) number\b|数字だけ|数字のみ|只(?:回答|输出|輸出|写|寫|给|給|要)?数字|只(?:给|給|要)數字|"
              r"只(?:回答|输出|輸出)?數字|только числ|s[oó]lo (?:con )?el número|apenas (?:com )?o número|só (?:com )?o número",
    "json": r"JSON\s*(?:만|으로만|형식으로만|only)|\bonly (?:output |return )?(?:valid )?JSON\b|JSONだけ|只(?:输出|輸出)\s*JSON|"
            r"только JSON|solo JSON|apenas JSON",
    "code": r"코드만|\bcode only\b|\bonly (?:the )?code\b|コードだけ|只(?:要|给|給)?(?:代码|代碼)|только код|solo el código|"
            r"apenas o código|"
            # a request to write code: the answer is code, not chat
            r"(?:파이썬|Python|자바스크립트|JavaScript)\s*(?:으로|로)?\s*.*코드\s*(?:를|좀)?\s*(?:써|짜|작성)|"
            r"\bwrite (?:a |some )?(?:Python|JavaScript|C#|Java|C\+\+)? ?(?:code|function|script|program)\b|"
            r"(?:Python|JavaScript)(?:の)?コードを書いて|(?:写|寫)一段.*(?:代码|代碼|程式碼)|"
            r"(?:напиши|составь) (?:код|функцию|программу)|escribe (?:un )?código|escreva (?:um )?código",
    "translate": r"번역해|번역만|\btranslate\b|翻訳して|翻译|翻譯|переведи|traduce|traduza|"
                 # "how do you say X in <language>", "put this into <language>", per language
                 r"(?:영어|한국어|일본어|중국어|번체|간체|러시아어|스페인어|포르투갈어)로.{0,30}(?:뭐라고|어떻게 말|바꿔|옮겨)|"
                 r"뭐라고\s*해.*(?:영어|한국어|일본어|중국어|러시아어|스페인어|포르투갈어)|"
                 r"(?:\b(?:say|put (?:this|it) into)\b.*|[\"“«'].+[\"”»']\s+in\s+)(?:English|Korean|Japanese|(?:Simplified |Traditional )?Chinese|Russian|Spanish|Portuguese)\b|"
                 r"(?:英語|韓国語|日本語|中国語|簡体字中国語|繁体字中国語|ロシア語|スペイン語|ポルトガル語)(?:で何と|にして|に訳)|"
                 r"(?:用|翻成|翻译成|翻譯成)(?:英|韩|韓|日|俄|西班牙|葡萄牙|中|繁体中|繁體中|简体中|簡體中)?(?:语|語|文)|怎么说|怎麼說|"
                 r"по-(?:английски|корейски|японски|китайски|русски|испански|португальски)|"
                 r"c[oó]mo se dice|como se diz|traduzir|traducir",
    # "say X and nothing else": the answer is exactly what was asked for, in every language
    "only": r"mais nada|(?:만|라고만)\s*(?:답|대답|출력|말|써|적어)|설명\s*없이|\bnothing else\b|\bno explanation\b|"
            r"\bjust (?:say|write|reply|answer|output|return)\b|\b(?:say|write|reply|answer|output|return) only\b|"
            r"とだけ|だけ(?:を)?(?:答え|書い|言っ|出力)|説明(?:は)?(?:不要|なし|しないで)|只(?:回答|说|說|写|寫|输出|輸出|返回)|"
            r"不要(?:解释|解釋)|больше ничего|без объяснений|только (?:ответ|напиши|скажи|выведи)|nada más|sin explicaci|"
            r"solo (?:responde|escribe|di|devuelve)|nada mais|sem explica|apenas (?:responda|escreva|diga|devolva)|"
            r"só (?:responda|escreva|diga)",
}
_EXACT_RE = {k: re.compile(v, re.I) for k, v in _EXACT.items()}
# A plain tone is asked for in two ways: naming the cat voice and turning it down, or naming a normal
# voice and asking to speak in it. Built from those parts, so new wordings are covered too.
_CAT_VOICE = (r"(?:(?<![그마])냥(?!이|펀치)[냥체]*(?:\s*(?:소리|말투|체|어투))?|(?:고양이|냥이)\s*(?:말투|어투|체|흉내|소리|컨셉|처럼\s*(?:말|얘기|이야기|대답|답))"
              r"|야옹\S{0,3})")
_NO = (r"(?:말고|말아|마(?=$|[\s.!?~]|세요|요)|말(?=$|[\s.!?~])|금지|그만|빼|뺀|떼|없이|싫|별로|질려|집어치|안\s*(?:했으면|붙|써|쓰|하면)"
       r"|(?:하|붙이|쓰|거리|넣|내)지\s*(?:는\s*)?(?:말|마|않))")
_SAY = r"(?:말(?!투)|답|대답|얘기|이야기|설명|해\s*(?:줘|줄|주|봐)|하자|해(?=$|[\s.!?~])|바꿔|바꾸|부탁|써\s*(?:줘|주))"
PLAIN_ON = re.compile(
    _CAT_VOICE + r"\s*(?:은|는|을|를|이|가|좀|도|거리)?.{0,6}?" + _NO + r"|"
    r"(?:일반|평범|보통|평소|격식|정중|딱딱|진지)\S*(?:\s*(?:있는|갖춘|차린))?\s*(?:말투|어투|문체|톤)|"
    r"(?:평범하게|평소처럼|평소대로|정상적으로|격식\s*있게|정중하게|사람처럼|존댓말로(?:만)?|존대로)\s*(?:\S+\s+){0,3}?" + _SAY + r"(?!\s*(?:알려|추천|쓰는)|하는)|"
    r"존댓말로만|"
    r"\b(?:no|no more|without|stop|quit|drop|skip|lose|cut|turn off|don'?t (?:use|do)|enough) (?:the |that |your |with (?:the |that )?)?(?:meow(?:s|ing)?|(?:cat|kitty)[- ](?:voice|talk|speak|style|words?|tone|act|thing|persona))\b|"
    r"\bdon'?t meow\b|"
    r"\bplain(?:ly| tone| style| voice)\b|\b(?:speak|talk|answer|reply|write)\b.{0,12}\b(?:normally|formally|like a (?:normal |regular |real )?(?:human|person)|"
    r"(?:in|with) a (?:normal|formal|regular|neutral) (?:tone|voice|way|style))\b|"
    r"普通に話して|猫語(?:は)?(?:やめ|なし)|正常(?:地)?说话|正常(?:地)?說話|不要(?:用)?猫|без мяу|говори обычно|sin miau|habla normal|sem miau|fale normalmente", re.I)
PLAIN_OFF = re.compile(r"다시\s*(?:고양이|냥)\s*(?:말투|체)|냥체\s*(?:로|다시)|(?:고양이|냥)\s*말투로\s*(?:해|말)|"
                       r"(?<!no )(?<!more )(?<!stop )(?<!the )\b(?:cat|meow) (?:voice|style|talk) (?:again|back|please)\b|\bmeow again\b", re.I)


# The same two requests in the other six languages (Korean and English above).
PLAIN_ON_ML = re.compile(
    # ko, en: more ways to say it (the word for the tone and the wish, not whole sentences)
    r"(?:차분|담담|담백|깔끔|공손|예의|사무적)\S*(?:\s*(?:있게|있는|바르게))?\s*(?:대답|답(?:해|변)|말해|말씀|말투|문체|톤)|말끝에\S*\s*[^.?!]{0,14}(?:붙이지|빼)|장난\S*\s*(?:말투|톤)\S*\s*(?:빼|말고|그만)|"
    r"\b(?:leave out|skip|cut out|no|without)\b[^.?!]{0,24}\b(?:meows?|cat (?:sounds?|noises?)|playful tone)\b|"
    r"\b(?:neutral|formal|polite|business-?like|professional|serious|calm)\b[^.?!]{0,16}\b(?:tone|style|register|voice)\b(?!\s*guide)|\b(?:be|answer|reply|speak|explain)\b[^.?!]{0,12}\b(?:formal(?:ly)?|politely|courteous(?:ly)?)\b|"
    # ja
    r"猫(?:語|っぽ|みたい|の(?:口調|まね|真似|話し方|鳴き声|しゃべり方))[^。？?]{0,8}(?:じゃなく|ではなく|なし|やめ|禁止|いらない|しないで)|"
    r"「?にゃ[ーあん]*」?[^。？?]{0,8}(?:なし|つけない|つけず|やめ|禁止|いらない)|"
    r"(?:普通|丁寧|真面目|まじめ|落ち着いた|淡々と|標準的|改まった)\S{0,4}(?:口調|言葉|文体|語り口|話し方|話して|答えて|しゃべって)|(?:敬語|丁寧語|標準語)で|"
    # zh
    r"(?:不要|别|別|不用|停止|不准|去掉)[^。？?，,]{0,8}(?:[猫貓](?:咪|语|語|叫|腔)|喵|[猫貓]的?(?:语气|語氣|口吻|口气|口氣))|[别別][装裝][猫貓]|"
    r"(?:正常|普通|正式|平静|平靜|平实|平實|严肃|嚴肅|礼貌|禮貌)[^。？?，,]{0,3}(?:语气|語氣|口吻|口气|口氣|风格|風格|说话|說話|回答)|像人一[样樣][说說]|"
    # ru
    r"без\s+(?:«?мяу|кошач|мяукан|смайлик)|не\s+(?:мяукай|мяукайте|добавляй\S*\s+«?мяу)|хватит\s+(?:мяукать|изображать\s+кош)|"
    r"(?:обычн|нейтральн|официальн|делов|спокойн|серь[её]зн)\S*\s+(?:тон|стил|язык|голос)|"
    r"(?:говори|говорите|отвечай|отвечайте|пиши|пишите)\S*,?\s+(?:пожалуйста,?\s+)?(?:обычно|официально|нормально|серь[её]зно|вежливо|как\s+(?:обычный\s+)?человек)|"
    # es
    r"\b(?:sin|(?<!no )(?<!nunca )deja\s+(?:de|los?)|basta\s+de|nada\s+de|no\s+(?:pongas|uses|digas|añadas))\s+(?:\S+\s+){0,2}?[«\"']?(?:miau|maullid|maullar|(?:hablar|hacer|sonar|sonidos|voz|tono|lenguaje|palabras)\s+(?:como\s+|de\s+)?(?:un\s+)?gat)|"
    r"\b(?:tono|estilo|lenguaje|registro)\s+(?:\S+\s+)?(?:normal|formal|neutro|neutral|serio|tranquilo|profesional|empresarial)|"
    r"\b(?:habla|hable|responde|responda|contesta|conteste|escribe)(?:me)?,?\s+(?:por\s+favor,?\s+)?(?:normal|formalmente|en\s+serio|con\s+formalidad|como\s+una\s+persona|de\s+usted)|"
    # pt
    r"\b(?:sem|pare\s+(?:de|com)|chega\s+de|nada\s+de|não\s+(?:coloque|use|diga|ponha))\s+(?:\S+\s+){0,2}?[«\"']?(?:miau|miad|miar|(?:falar|imitar|sons|voz|tom|linguagem|palavras)\s+(?:como\s+|de\s+)?(?:um\s+)?gat)|"
    r"\btom\s+(?:\S+\s+)?(?:normal|formal|neutro|sério|calmo|profissional|empresarial)|"
    r"\b(?:fale|responda|escreva)(?:-me)?,?\s+(?:por\s+favor,?\s+)?(?:normal|normalmente|formalmente|de\s+(?:maneira|forma|modo)\s+formal|com\s+formalidade|como\s+uma\s+pessoa)", re.I)
PLAIN_OFF_ML = re.compile(
    r"다시\s*고양이\s*(?:처럼|같이)|냥체\s*(?:써도|해도|쓰)|원래\s*말투\S*\s*(?:더\s*좋|돌아|해|말해|써)|\b(?:like a cat again|cat again|be (?:a cat|yourself) again|your usual voice)\b|"
    r"(?:また|もう|再び)[^。？?]{0,6}猫|猫(?:語|の口調)[^。？?]{0,6}(?:戻|でいい|でお願い|で話)|いつもの口調|"
    r"(?:再|恢复|恢復|变回|變回|重新|继续|繼續)[^。？?]{0,8}(?:[猫貓]|喵|原来的语气|原來的語氣)|"
    r"(?:снова|опять)[^.?!]{0,20}(?:кош|мяу)|верни(?:сь)?\S*\s+[^.?!]{0,14}(?:кошач|обычн\S+\s+тон)|"
    r"\b(?:vuelve\s+a|otra\s+vez|de\s+nuevo|ya\s+puedes)\b[^.?!]{0,24}(?:gat[ao]|miau)|"
    r"\b(?:volte\s+a|outra\s+vez|de\s+novo|já\s+pode)\b[^.?!]{0,24}(?:gat[ao]|miau)", re.I)
# A text written for somebody else (a mail, a notice): Hybrid adds no cat style to it.
_WRITING = re.compile(
    r"(?:메일|편지|공지|안내문|사과문|보고서|공문|초대장|자기소개서|문구|인사말)\S{0,2}\s*(?:\S+\s*){0,2}(?:써|작성|만들|보내)|정중하게|공손하게|"
    r"\b(?:write|draft|compose)\b.{0,40}\b(?:e-?mail|letter|notice|apology|message|report|invitation|request)\b|\brewrite\b.{0,30}\b(?:polite|formal)|"
    r"(?:メール|手紙|お知らせ|案内文|お詫び|報告書|招待状|文)を?(?:書いて|作って|作成)|敬語に|丁寧にして|"
    r"[写寫][^。？?]{0,12}(?:邮件|郵件|通知|信|道歉|公告|报告|報告|邀请|邀請)|(?:напиши|составь)\S*\s+(?:\S+\s+){0,2}(?:письмо|объявление|извинение|уведомление|приглашение|сообщение)|"
    r"\b(?:escribe|redacta|escreva|redija)\S*\s+(?:\S+\s+){0,3}(?:correo|carta|aviso|disculpa|mensaje|invitación|e-?mail|desculpas|mensagem|convite|comunicado)", re.I)


def neutral_task(q: str, answer: str) -> bool:
    """Code, an exact answer, a translation, or a text for somebody else: nothing is added to the reply."""
    return "```" in (answer or "") or bool(exact_kind(q) or _WRITING.search(q or ""))


_REQUEST_WORDS = re.compile(
    r"(?:앞으로|지금|이제|오늘)(?:부터)?(?:는|은)?|제발|그냥|좀|그리고|이모티콘(?:이랑|하고|도|은|을)?|진지하게|편하게|정중하게|제대로|"
    r"(?:대답|답변|답|말|얘기|이야기|설명)(?:을|만|해|하)*\s*(?:들어)?|들어|해\s*|주(?:세요|실래요|시겠어요|면)|줘(?:요|라)?|줄래(?:요)?|"
    r"부탁(?:해요?|드려요|합니다)?|(?:으)?로만?|싫어|별로야?|있는|하고|please|stop|no|talk|from now on|now|just|answer|reply|talk|speak|to me|in|with|a|and|can|could|you|me", re.I)


def split_plain(q: str) -> str | None:
    """The question that came with a plain-tone request ("일반적인 말투로 설명해 줘. 바닷물은 왜 짜?" ->
    "바닷물은 왜 짜?"), or None when the message is only the request."""
    if not PLAIN_ON.search(q or ""):
        if not PLAIN_ON_ML.search(q or ""):
            return None
        parts = [p for p in re.split(r"(?<=[.!?。！？])\s*", q) if p.strip()]
        rest = " ".join(p for p in parts if not PLAIN_ON_ML.search(p)).strip()
        return rest or (q if re.search(r"[?？:：]", q) else None)
    parts = [p for p in re.split(r"(?<=[.!?。！？])\s*", q) if p.strip()]
    rest = " ".join(p for p in parts if not PLAIN_ON.search(p)).strip()
    if len(re.findall(r"[^\W\d_]", _REQUEST_WORDS.sub(" ", rest))) >= 3:
        return rest
    left = _REQUEST_WORDS.sub(" ", PLAIN_ON.sub(" ", q))
    # the question shares its sentence with the request: answer the whole message
    return q if len(re.findall(r"[^\W\d_]", left)) >= 4 else None


def exact_kind(q: str) -> str | None:
    for k, r in _EXACT_RE.items():
        if r.search(q or ""):
            return k
    return None


def plain_request(q: str) -> bool | None:
    """True: the user asks for a plain tone from now on; False: the cat style back; None: neither."""
    if PLAIN_OFF.search(q or "") or PLAIN_OFF_ML.search(q or ""):
        return False
    if PLAIN_ON.search(q or "") or PLAIN_ON_ML.search(q or ""):
        return True
    return None


_EMOTE = re.compile(r"\s*(?:«:3»|>:3|[:;]-?[3DPpwW](?![A-Za-z0-9])|[-^>;TQ][wWoO][-^<;TQ]|OwO|UwU|owo|uwu|x3|=\^\.\^=|"
                    r"\(=\^･ω･\^=\))")
_CAT_WORDS = re.compile(r"(?<!HGAI)(?<!HGAI )(?<!stands for)(?<!stands for )[,，、]?\s*(?:meow|miau|мяу|にゃ(?:ん|ー|あ)?|喵[～~]?)(?=[\s.,!?。！？…，、]|$)[,，]?", re.I)


def _sounds(t: str) -> str:
    """Without stage actions and meows: "(꾹꾹이) 고로롱~ 쉬어도 돼." -> "쉬어도 돼." """
    from .persona import EXTRA, LEXICON
    ko = LEXICON["ko"]
    acts = sorted([*ko["action"], *EXTRA["ko"]["action"]], key=len, reverse=True)
    t = re.sub(r"\s*\((?:" + "|".join(map(re.escape, acts)) + r")\)\s*", " ", t)
    snd = sorted([*ko["sound"], *ko["purr"]], key=len, reverse=True)
    return re.sub(r"(?<![가-힣])(?:" + "|".join(map(re.escape, snd)) + r")(?![가-힣])[.,!?~…]*\s*", "", t).strip()


def decat(text: str, lang: str) -> str:
    """Remove the cat style from Hybrid's own text (rule, card, fallback): 냥 endings, cat
    words, emoticons. Content is kept as is."""
    t = _EMOTE.sub("", text or "")
    if lang == "ko":
        t = re.sub(r"^냥[?!~.]*\s*", "", t)
        t = re.sub(r"다냥", "다", t)
        t = re.sub(r"(?<=[가-힣])(?<![^가-힣][그마성사])(?<!^[그마성사])냥(?=[\s.,!?~]|$)", "", t)   # not 그냥, 사냥
        bare = _sounds(t)
        t = bare if len(re.findall(r"[가-힣A-Za-z0-9]", bare)) >= 2 else t
    else:
        t = _CAT_WORDS.sub("", t)
        t = re.sub(r"にゃ(?=[。！？、]|$)", "", t)
    t = re.sub(r"\s+([.,!?。！？])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def number_only(text: str) -> str | None:
    """The single result number of a calculator reply ("계산하면 42다냥 :3" -> "42")."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", _EMOTE.sub("", text or ""))
    return nums[-1] if nums else None

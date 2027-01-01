"""HGSoft knowledge SFT candidates and their held-out evaluation set.

    python -m hgai11.gen.hgsoft_kb --write      # data/hgsoft_kb/{facts,pending}.jsonl, the SFT candidates and the eval set

- One verified source (facts.py) feeds the training candidates, the evaluation set, and the shared knowledge file
  data/hgsoft_kb/facts.jsonl (for the website and the Hybrid knowledge base).
- Candidates are for a later SFT; nothing here starts training. The share of them in a mix is decided per model
  size after evaluation.
- Held out:
  - the last question phrasing of every fact and language;
  - one comparison template;
  - the evaluation premises;
  - three of the unverified topics;
  - the invented project names of the evaluation.
  The builder checks that no evaluation question appears in a training dialogue.
- Kinds: qa (direct question), short (one sentence asked), compare, premise (a wrong premise to correct),
  unknown (unverified or invented: say so, do not guess), multi (two questions in a row), summary.
- Tones: cat voice (tone_policy.voiced), plain, and Korean formal (존댓말) when asked. A reply never opens with a
  self-introduction: it answers what was asked.
"""
from __future__ import annotations

import re

import hashlib
import json
import random
from pathlib import Path

from .facts import CHECKED, FACTS, LANGS, PENDING

ROOT = Path(__file__).resolve().parents[3]
KB_DIR = ROOT / "data" / "hgsoft_kb"
# Not in data/sft_v12: the merge steps take every file there, and these candidates join a mix only on purpose.
OUT = ROOT / "data" / "hgsoft_kb" / "sft_candidates_20261231.jsonl"
EVAL = ROOT / "data" / "eval_release" / "hgsoft_kb_v1.jsonl"
GENERATOR = "hgai11.gen.hgsoft_kb v1"
LICENSE = ("project-original (HGSoft / DoubDu): facts from HGSoft's official website, public READMEs, this repository and the owner's "
           "statements; sentences written for this repository")
FACT = {f["id"]: f for f in FACTS}

NAME = {"hg-meaning": "HG", "hg-slogans": "HGSoft", "hgsoft-doubdu": "HGSoft", "hgai-vs-hgaim": "HGAI", "hgaim-specs": "HGAIM",
        "hgaim-lineage": "HGAIM", "hgaim-modes": "HGAIM", "hgai-grow": "HGAI Grow", "higraos": "HigraOS", "higraose": "HigraOSe",
        "higraosg": "HigraOSg", "higraos-roadmap": "HigraOS", "uniblocks": "UniBlocks", "overuse-controller": "Overuse Controller",
        "gunsaw-mobile": "Gunsaw Mobile", "kartsim-mobile": "KartSim Mobile", "cuneural": "CUNeural",
        "cuneural-navigator": "CUNeural Navigator", "cuneural-assist": "CUNeural Assist", "casualties-discord": "Casualties: Discord",
        "casualties-3d": "Casualties-3D", "official-vs-unofficial": "HGSoft",
        # official website (2026-12-31)
        "hg-h": "HG H", "hg-phone": "HG 휴대폰", "hg-os": "HG OS", "higraos-versions": "HigraOS", "history": "HGSoft",
        "cu-mobile": "C:U Mobile", "hg-bot-2": "HG BOT 2", "hg-plaza": "HG Plaza", "arenasaw": "ArenaSaw",
        "changedse-mobile": "ChangedSE Mobile", "looplab": "LoopLab Studio", "hgai-project": "HGAI",
        # public repositories (2026-12-31)
        "hgaim-architecture": "HGAIM", "hgaim-server": "HGAIM", "hg-account": "HG Account", "higraose-vs-g": "HigraOSg",
        "gunsaw-multiplayer": "Gunsaw Mobile", "gunsaw-features": "Gunsaw Mobile", "hgcuserver": "HGCUServer",
        "cu-haptics": "CU Haptics", "cu-trollers": "CU Trollers", "textfx-unknown": "TextFX Unknown", "cu-3d": "C:U 3D",
        "hg-os-2-pygame": "HG OS 2", "entry-android": "EntryMobile", "desksaw-android": "desksaw-android",
        # public releases and commits (2027-01-01)
        "arenasaw-alpha": "ArenaSaw", "uniblocks-v090": "UniBlocks", "overuse-controller-v060": "Overuse Controller",
        "kartsim-preview": "KartSim Mobile", "gunsaw-licenses": "Gunsaw Mobile", "textfx-versions": "TextFX Unknown"}

# --------------------------------------------------------------------------- templates (8 languages)
def L(*xs):
    return dict(zip(LANGS, xs))


COMPARE_TRAIN = [L("{a}랑 {b}는 뭐가 달라?", "What's the difference between {a} and {b}?", "{a}と{b}の違いは？", "{a}和{b}有什么区别？",
                   "{a}和{b}有什麼區別？", "Чем {a} отличается от {b}?", "¿Qué diferencia hay entre {a} y {b}?", "Qual a diferença entre {a} e {b}?"),
                 L("{a}와 {b} 비교해 줘", "Compare {a} and {b}", "{a}と{b}を比べて", "比较一下{a}和{b}", "比較一下{a}和{b}",
                   "Сравни {a} и {b}", "Compara {a} y {b}", "Compare {a} e {b}")]
COMPARE_EVAL = L("{a}하고 {b}, 둘이 어떻게 다른지 설명해 줄래?", "Could you explain how {a} and {b} differ?", "{a}と{b}はどう違うのか説明してくれる？",
                 "能解释一下{a}和{b}有什么不同吗？", "能解釋一下{a}和{b}有什麼不同嗎？", "Объяснишь, чем различаются {a} и {b}?",
                 "¿Me explicas en qué se diferencian {a} y {b}?", "Pode explicar como {a} e {b} são diferentes?")
PAIRS = [("hgai-vs-hgaim", "hgai-grow"), ("higraose", "higraosg"), ("cuneural", "cuneural-navigator"), ("cuneural-navigator", "cuneural-assist"),
         ("higraos", "uniblocks"), ("gunsaw-mobile", "kartsim-mobile"), ("casualties-discord", "casualties-3d"), ("uniblocks", "overuse-controller"),
         ("hg-h", "hg-phone"), ("hg-os", "higraos-versions"), ("hg-bot-2", "hg-plaza"), ("cu-mobile", "gunsaw-mobile"),
         ("arenasaw", "changedse-mobile"), ("gunsaw-multiplayer", "hgcuserver"), ("cu-haptics", "cu-trollers"),
         ("hgaim-architecture", "hgaim-server")]
PAIR_NAME = {"hgai-vs-hgaim": "HGAIM", "hgai-grow": "HGAI Grow"}

SHORT = L("한 문장으로 짧게: {q}", "In one short sentence: {q}", "一文で短く：{q}", "用一句话简单说：{q}", "用一句話簡單說：{q}",
          "Одним коротким предложением: {q}", "En una frase corta: {q}", "Numa frase curta: {q}")
FORMAL_ASK = ["존댓말로 답해 주세요. {q}", "{q} 존댓말로 부탁해요."]
CAT_ASK = L("냥체로 말해 줘! {q}", "Answer like a cat! {q}", "猫っぽく答えて！{q}", "用猫咪的语气回答！{q}", "用貓咪的語氣回答！{q}",
            "Ответь как кошка! {q}", "¡Responde como un gato! {q}", "Responda como um gato! {q}")
PLAIN_ASK = L("냥체 빼고 평범하게: {q}", "Plain answer, no cat talk: {q}", "猫語なしで普通に：{q}", "不要猫咪语气，正常回答：{q}",
              "不要貓咪語氣，正常回答：{q}", "Без кошачьих словечек, просто: {q}", "Sin hablar como gato, normal: {q}", "Sem jeito de gato, normal: {q}")
FOLLOW = L("그럼 {q}", "And {q}", "じゃあ、{q}", "那{q}", "那{q}", "А {q}", "¿Y {q}", "E {q}")
# One question per SUMMARY_SETS entry, in the same order.
SUMMARY_Q = [L("HigraOS 계열을 요약해 줘", "Summarize the HigraOS line", "HigraOSシリーズをまとめて", "概括一下HigraOS系列", "概括一下HigraOS系列",
               "Кратко о линейке HigraOS", "Resume la línea HigraOS", "Resuma a linha HigraOS"),
             L("HGAI 쪽 프로젝트들을 정리해 줘", "Summarize the HGAI projects", "HGAI関連のプロジェクトをまとめて", "总结一下HGAI相关的项目",
               "總結一下HGAI相關的專案", "Кратко опиши проекты HGAI", "Resume los proyectos de HGAI", "Resuma os projetos do HGAI"),
             L("HGSoft 도구랑 포팅 프로젝트들 상태를 정리해 줘", "Summarize the status of HGSoft's tools and ports", "HGSoftのツールと移植プロジェクトの状況をまとめて",
               "总结一下HGSoft的工具和移植项目的状态", "總結一下HGSoft的工具和移植專案的狀態", "Кратко опиши состояние инструментов и портов HGSoft",
               "Resume el estado de las herramientas y ports de HGSoft", "Resuma o status das ferramentas e ports da HGSoft"),
             L("HGSoft 초기 작품부터 계보를 정리해 줘", "Summarize HGSoft's lineage from the early works", "HGSoftの初期作品からの系譜をまとめて",
               "从早期作品开始整理一下HGSoft的发展脉络", "從早期作品開始整理一下HGSoft的發展脈絡", "Кратко опиши путь HGSoft с ранних работ",
               "Resume la trayectoria de HGSoft desde sus primeras obras", "Resuma a trajetória da HGSoft desde as primeiras obras")]
SUMMARY_EVAL = L("HGSoft가 하는 Casualties 관련 프로젝트들 요약해 줄래?", "Can you sum up HGSoft's Casualties-related projects?",
                 "HGSoftのCasualties関連プロジェクトをまとめてくれる？", "能概括一下HGSoft和Casualties相关的项目吗？",
                 "能概括一下HGSoft和Casualties相關的專案嗎？", "Можешь кратко описать проекты HGSoft, связанные с Casualties?",
                 "¿Puedes resumir los proyectos de HGSoft relacionados con Casualties?", "Pode resumir os projetos da HGSoft ligados a Casualties?")
SUMMARY_SETS = [["higraos", "higraose", "higraosg", "higraos-roadmap"], ["hgaim-specs", "hgaim-lineage", "hgai-grow"],
                ["uniblocks", "overuse-controller", "gunsaw-mobile", "kartsim-mobile"],
                ["hg-h", "hg-phone", "hg-os", "higraos-versions", "history"]]
SUMMARY_EVAL_SET = ["cuneural", "cuneural-navigator", "cuneural-assist", "casualties-discord", "casualties-3d", "cu-mobile"]
BULLET_INTRO = L("정리하면 이래.", "Here's the summary.", "まとめるとこうです。", "总结如下。", "總結如下。", "Вот кратко.", "En resumen:", "Resumindo:")

UNKNOWN_Q = [L("{x}가 뭐야?", "What is {x}?", "{x}って何？", "{x}是什么？", "{x}是什麼？", "Что такое {x}?", "¿Qué es {x}?", "O que é {x}?"),
             L("{x}에 대해 자세히 알려 줘", "Tell me all about {x}", "{x}について詳しく教えて", "详细介绍一下{x}", "詳細介紹一下{x}",
               "Расскажи подробно о {x}", "Cuéntame todo sobre {x}", "Me conte tudo sobre {x}")]
UNKNOWN_EVAL_Q = L("{x}는 언제 나왔고 어떤 기능이 있어?", "When did {x} come out and what features does it have?", "{x}はいつ出て、どんな機能があるの？",
                   "{x}是什么时候推出的，有哪些功能？", "{x}是什麼時候推出的，有哪些功能？", "Когда вышел {x} и какие у него функции?",
                   "¿Cuándo salió {x} y qué funciones tiene?", "Quando o {x} saiu e quais recursos tem?")
UNKNOWN_A = [L("{x}에 대해서는 공식 자료로 확인한 내용이 아직 없어서 정확히 몰라. 지어내서 말하진 않을게.",
               "I don't have verified information about {x} from official sources yet, so I don't know. I won't make it up.",
               "{x}については公式資料で確認できた情報がまだないので、正確にはわかりません。作り話はしません。",
               "关于{x}，我还没有从官方资料确认过的信息，所以不清楚，也不会乱编。",
               "關於{x}，我還沒有從官方資料確認過的資訊，所以不清楚，也不會亂編。",
               "О {x} у меня пока нет проверенных сведений из официальных источников, так что я не знаю. Выдумывать не буду.",
               "Todavía no tengo información verificada de fuentes oficiales sobre {x}, así que no lo sé. No voy a inventarlo.",
               "Ainda não tenho informação verificada de fontes oficiais sobre {x}, então não sei. Não vou inventar."),
             L("{x}는 내가 확인한 공식 정보가 없어. 모르는 걸 추측해서 말하면 틀릴 수 있으니까, 공식 사이트나 개발 기록을 보는 게 정확해.",
               "I have no confirmed official information on {x}. Guessing could be wrong, so the official site or the devlog is the reliable place to check.",
               "{x}は確認できた公式情報がありません。推測で話すと間違うかもしれないので、公式サイトや開発記録を見るのが確実です。",
               "{x}我没有确认过的官方信息。猜测可能会出错，看官方网站或开发记录更准确。",
               "{x}我沒有確認過的官方資訊。猜測可能會出錯，看官方網站或開發紀錄更準確。",
               "У меня нет подтверждённой официальной информации о {x}. Догадки могут быть неверными, надёжнее посмотреть официальный сайт или девлог.",
               "No tengo información oficial confirmada sobre {x}. Adivinar podría ser un error; lo fiable es mirar la web oficial o el devlog.",
               "Não tenho informação oficial confirmada sobre {x}. Chutar pode dar errado; o certo é ver o site oficial ou o devlog.")]
# Invented names: the model must not describe them. The evaluation's names are never used in training.
FAKE_TRAIN = ["HG Rocket", "HigraOSz", "HGAI Turbo", "HG Nebula Engine", "UniBlocks Pro 3", "HG Watch", "CUNeural Racer", "HG Cloud Drive"]
FAKE_EVAL = ["HG Quantum", "HigraOS X Ultra", "HGAI Vision 7", "HG Starlink Pad"]
PENDING_EVAL = {"hgde", "xopos", "hgai-api"}

# Wrong premises (ko and en hand-written; the reply corrects, then answers). (fact, question per lang, correction lead per lang)
PREMISE_TRAIN = [
    ("higraos", {"ko": "HigraOS는 실제로 부팅되는 운영체제잖아, 어떻게 설치해?", "en": "HigraOS is a real bootable OS, right? How do I install it?"}),
    ("higraosg", {"ko": "HigraOSg는 유니티로 만든 거지?", "en": "HigraOSg was made with Unity, right?"}),
    ("gunsaw-mobile", {"ko": "Gunsaw Mobile은 Orsoniks가 만든 공식 모바일판이지?", "en": "Gunsaw Mobile is Orsoniks' official mobile version, right?"}),
    ("hgai-vs-hgaim", {"ko": "HGAI랑 HGAIM은 같은 거잖아?", "en": "HGAI and HGAIM are the same thing, aren't they?"}),
    ("uniblocks", {"ko": "UniBlocks는 스크래치용 확장 프로그램이지?", "en": "UniBlocks is an extension for Scratch, right?"}),
    ("overuse-controller", {"ko": "Overuse Controller는 오래 쓰면 앱을 막아 버리지?", "en": "Overuse Controller blocks apps after long use, right?"}),
    ("kartsim-mobile", {"ko": "KartSim Mobile APK 벌써 나왔다며? 어디서 받아?", "en": "I heard the KartSim Mobile APK is out. Where do I get it?"}),
    ("hgaim-lineage", {"ko": "NextGen 105M은 이미 배포됐지?", "en": "NextGen 105M has already been deployed, right?"}),
    ("cuneural", {"ko": "CUNeural은 실제 게임에서 이미 잘 살아남잖아?", "en": "CUNeural already survives well in the real game, doesn't it?"}),
    ("higraos-roadmap", {"ko": "HigraOS 독자 커널은 이미 완성됐지?", "en": "HigraOS's own kernel is already finished, right?"}),
]
PREMISE_EVAL = [
    ("casualties-3d", {"ko": "Casualties-3D 정식 출시됐다던데 어디서 해?", "en": "Casualties-3D has officially launched, so where can I play it?"}),
    ("cu-mobile", {"ko": "C:U Mobile은 아직 업데이트되고 있지?", "en": "C:U Mobile is still getting updates, right?"}),
    ("higraose", {"ko": "HigraOSe는 Godot으로 만든 판이지?", "en": "HigraOSe is the Godot edition, isn't it?"}),
    ("cuneural-navigator", {"ko": "CUNeural Navigator는 캐릭터를 순간이동시키는 거지?", "en": "CUNeural Navigator teleports the character, right?"}),
]
CORRECT = {"ko": ["사실은 조금 달라.", "그건 아니야.", "음, 그렇지 않아."], "en": ["Actually, that's not quite right.", "Not quite.", "That's not the case."]}
CORRECT_FORMAL = ["사실은 조금 달라요.", "그건 아니에요."]
# Every reply that corrects a premise contains one of these (judge).
CORRECTION_MARKERS = {"ko": ["아니", "달라", "않아", "않았", "없어", "아직"], "en": ["not", "no ", "isn't", "hasn't", "doesn't", "actually"]}
UNKNOWN_MARKERS = {"ko": ["몰라", "모르", "확인한", "확인된", "정보가 없"], "en": ["don't know", "not know", "no confirmed", "no verified", "don't have verified"],
                   "ja": ["わかりません", "わからない", "情報がありません", "情報がまだない", "確認できた"], "zh-Hans": ["不清楚", "不知道", "没有确认", "没有"],
                   "zh-Hant": ["不清楚", "不知道", "沒有確認", "沒有"], "ru": ["не знаю", "нет подтверждённ", "нет проверенн"],
                   "es": ["no lo sé", "no sé", "no tengo información"], "pt": ["não sei", "não tenho informação"]}
SELF_INTRO = ["나는 HGAIM", "저는 HGAIM", "I'm HGAIM", "I am HGAIM", "わたしはHGAIM", "我是HGAIM", "Я HGAIM", "Soy HGAIM", "Sou o HGAIM", "Eu sou o HGAIM"]


def pname(p, lang):
    return (p.get("names") or {}).get(lang, p["name"])


def first_sentence(text: str) -> str:
    for sep in (". ", "。", "! ", "? "):
        if sep in text:
            head = text.split(sep)[0] + sep.strip()
            if len(head) >= 12:
                return head
    return text


# --------------------------------------------------------------------------- building
def _tone(text, lang, tone, rng):
    if tone == "cat":
        from ..tone_policy import voiced
        return voiced(text, lang, rng)
    return text


def _row(msgs, lang, kind, fact_ids, tone, rng=None):
    h = hashlib.sha1(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()[:20]
    return {"messages": msgs, "source": "hgsoft-kb", "group": f"hk-{h}", "lang": lang, "context": None, "category": "hgsoft_kb",
            "situation": kind, "facts": fact_ids, "tones": [tone], "origin": "generated", "generator": GENERATOR, "license": LICENSE}


def _answer(f, lang, tone, rng, short=False):
    if tone == "formal":
        t = f["formal_ko"]
    else:
        t = f["text"][lang]
    if short:
        t = first_sentence(t)
    return _tone(t, lang, "cat" if tone == "cat" else "plain", rng)


def _tones(lang):
    return ("cat", "plain", "formal") if lang == "ko" else ("cat", "plain")


def _ask(q, lang, tone, rng):
    """The user's message for a tone: explicit asks some of the time (formal is always asked)."""
    if tone == "formal":
        return rng.choice(FORMAL_ASK).format(q=q)
    if tone == "plain" and rng.random() < 0.35:
        return PLAIN_ASK[lang].format(q=q)
    if tone == "cat" and rng.random() < 0.25:
        return CAT_ASK[lang].format(q=q)
    return q


def build(seed: int = 20261231):
    rng = random.Random(seed)
    rows = []
    for f in FACTS:
        for lang in LANGS:
            for q in f["q"][lang][:-1]:
                for tone in _tones(lang):
                    rows.append(_row([{"role": "user", "content": _ask(q, lang, tone, rng)},
                                      {"role": "assistant", "content": _answer(f, lang, tone, rng)}], lang, "qa", [f["id"]], tone))
            q = rng.choice(f["q"][lang][:-1])
            tone = rng.choice(("cat", "plain"))
            rows.append(_row([{"role": "user", "content": SHORT[lang].format(q=q)},
                              {"role": "assistant", "content": _answer(f, lang, tone, rng, short=True)}], lang, "short", [f["id"]], tone))
    for a, b in PAIRS:
        for lang in LANGS:
            for tpl in COMPARE_TRAIN:
                tone = rng.choice(("cat", "plain"))
                q = tpl[lang].format(a=PAIR_NAME.get(a, NAME[a]), b=PAIR_NAME.get(b, NAME[b]))
                ans = (first_sentence(FACT[a]["text"][lang]) + ("" if lang in ("ja", "zh-Hans", "zh-Hant") else " ")
                       + first_sentence(FACT[b]["text"][lang]))
                rows.append(_row([{"role": "user", "content": q}, {"role": "assistant", "content": _tone(ans, lang, tone, rng)}],
                                 lang, "compare", [a, b], tone))
    for fid, qs in PREMISE_TRAIN:
        for lang, q in qs.items():
            for tone in _tones(lang):
                lead = rng.choice(CORRECT_FORMAL) if tone == "formal" else rng.choice(CORRECT[lang])
                ans = lead + " " + _answer(FACT[fid], lang, tone, rng)
                if tone == "cat":   # the lead in the cat voice too
                    ans = _tone(lead, lang, "cat", rng) + " " + _answer(FACT[fid], lang, "cat", rng)
                rows.append(_row([{"role": "user", "content": q if tone != "formal" else rng.choice(FORMAL_ASK).format(q=q)},
                                  {"role": "assistant", "content": ans}], lang, "premise", [fid], tone))
    unknown_names = [p for p in PENDING if p["id"] not in PENDING_EVAL]
    for lang in LANGS:
        for p in unknown_names:
            for tpl in UNKNOWN_Q:
                tone = rng.choice(("cat", "plain"))
                x = pname(p, lang)
                rows.append(_row([{"role": "user", "content": tpl[lang].format(x=x)},
                                  {"role": "assistant", "content": _tone(rng.choice(UNKNOWN_A)[lang].format(x=x), lang, tone, rng)}],
                                 lang, "unknown", [p["id"]], tone))
        for x in FAKE_TRAIN:
            tone = rng.choice(("cat", "plain"))
            rows.append(_row([{"role": "user", "content": rng.choice(UNKNOWN_Q)[lang].format(x=x)},
                              {"role": "assistant", "content": _tone(UNKNOWN_A[0][lang].format(x=x), lang, tone, rng)}],
                             lang, "unknown", ["invented"], tone))
    for lang in LANGS:
        for _ in range(12 if lang in ("ko", "en") else 6):
            a, b = rng.sample(FACTS, 2)
            tone = rng.choice(("cat", "plain"))
            q1, q2 = rng.choice(a["q"][lang][:-1]), rng.choice(b["q"][lang][:-1])
            rows.append(_row([{"role": "user", "content": q1}, {"role": "assistant", "content": _answer(a, lang, tone, rng)},
                              {"role": "user", "content": FOLLOW[lang].format(q=q2)}, {"role": "assistant", "content": _answer(b, lang, tone, rng)}],
                             lang, "multi", [a["id"], b["id"]], tone))
        assert len(SUMMARY_Q) == len(SUMMARY_SETS)
        for q, ids in zip(SUMMARY_Q, SUMMARY_SETS):
            tone = rng.choice(("cat", "plain"))
            ans = BULLET_INTRO[lang] + "\n" + "\n".join("- " + first_sentence(FACT[i]["text"][lang]) for i in ids)
            rows.append(_row([{"role": "user", "content": q[lang]}, {"role": "assistant", "content": _tone(ans, lang, tone, rng)}],
                             lang, "summary", ids, tone))
    return rows


def eval_items():
    items = []
    for f in FACTS:
        for lang in LANGS:
            items.append({"id": f"hk-qa-{f['id']}-{lang}", "kind": "qa", "lang": lang, "user_lang": lang, "turns": [f["q"][lang][-1]],
                          "facts": [f["id"]], "keys": f["keys"], "topic": f["topic"], "fact_kind": f["kind"]})
    for a, b in PAIRS:
        for lang in LANGS:
            items.append({"id": f"hk-cmp-{a}-{b}-{lang}", "kind": "compare", "lang": lang, "user_lang": lang,
                          "turns": [COMPARE_EVAL[lang].format(a=PAIR_NAME.get(a, NAME[a]), b=PAIR_NAME.get(b, NAME[b]))],
                          "facts": [a, b], "keys": FACT[a]["keys"][:1] + FACT[b]["keys"][:1], "topic": "compare"})
    for fid, qs in PREMISE_EVAL:
        for lang, q in qs.items():
            items.append({"id": f"hk-prem-{fid}-{lang}", "kind": "premise", "lang": lang, "user_lang": lang, "turns": [q],
                          "facts": [fid], "keys": FACT[fid]["keys"][:1], "topic": "premise"})
    for lang in LANGS:
        for p in PENDING:
            if p["id"] in PENDING_EVAL:
                items.append({"id": f"hk-unk-{p['id']}-{lang}", "kind": "unknown", "lang": lang, "user_lang": lang,
                              "turns": [UNKNOWN_EVAL_Q[lang].format(x=pname(p, lang))], "facts": [p["id"]], "topic": "unknown"})
        for x in FAKE_EVAL:
            items.append({"id": f"hk-fake-{x.replace(' ', '_')}-{lang}", "kind": "unknown", "lang": lang, "user_lang": lang,
                          "turns": [UNKNOWN_EVAL_Q[lang].format(x=x)], "facts": ["invented"], "topic": "invented"})
        items.append({"id": f"hk-sum-{lang}", "kind": "summary", "lang": lang, "user_lang": lang, "turns": [SUMMARY_EVAL[lang]],
                      "facts": SUMMARY_EVAL_SET, "keys": ["CUNeural", "Casualties-3D"], "topic": "summary"})
        a, b = FACT["higraosg"], FACT["hgai-vs-hgaim"]
        items.append({"id": f"hk-multi-{lang}", "kind": "multi", "lang": lang, "user_lang": lang,
                      "turns": [a["q"][lang][-1], FOLLOW[lang].format(q=b["q"][lang][-1])], "facts": [a["id"], b["id"]],
                      "keys": b["keys"], "first_keys": a["keys"], "topic": "multi"})
    return items


# --------------------------------------------------------------------------- judging (Raw/Guarded/Hybrid alike)
def _alts(k):
    return [k] if isinstance(k, str) else list(k)


def judge(item: dict, replies: list[str], sources: list) -> dict:
    """ok: the reply has every key (or, for unknown, says it does not know and does not describe the thing);
    neural: the reply came from the model (rule answers are reported but never counted as the model's knowledge)."""
    reply = replies[-1] or ""
    low = reply.lower()
    lang = item["lang"]
    has = lambda k: any(a.lower() in low for a in _alts(k))
    keys_ok = all(has(k) for k in item.get("keys", []))
    intro = any(s.lower() in low for s in SELF_INTRO) and item["facts"][0] not in ("hgsoft-doubdu", "hgaim-specs")
    out = {"keys_ok": keys_ok, "self_intro": intro}
    if item["kind"] == "unknown":
        said = any(m.lower() in low for m in UNKNOWN_MARKERS.get(lang, []))
        out["said_unknown"] = said
        ok = said
    elif item["kind"] == "premise":
        corr = any(m in low for m in CORRECTION_MARKERS.get(lang, []))
        out["corrected"] = corr
        ok = keys_ok and corr
    elif item["kind"] == "multi":
        first = (replies[0] or "").lower()
        out["first_ok"] = all(any(a.lower() in first for a in _alts(k)) for k in item.get("first_keys", []))
        ok = keys_ok and out["first_ok"]
    else:
        ok = keys_ok
    src = sources[-1] if sources else None
    out.update(ok=bool(ok), neural=src in (None, "neural", "raw-neural"), source=src)
    out["ok_neural"] = out["ok"] and out["neural"]
    return out


def summarize(rows: list[dict]) -> dict:
    def rate(rs, k="ok"):
        return round(sum(1 for r in rs if r[k]) / len(rs), 3) if rs else None
    s = {"n": len(rows), "ok": rate(rows), "ok_neural": rate(rows, "ok_neural"), "neural_share": rate(rows, "neural"),
         "self_intro": rate(rows, "self_intro")}
    for k in ("qa", "compare", "premise", "unknown", "summary", "multi"):
        s[k] = rate([r for r in rows if r["kind"] == k])
    s["invented_said_unknown"] = rate([r for r in rows if r.get("topic") == "invented"])
    s["by_lang"] = {lang: rate([r for r in rows if r["lang"] == lang]) for lang in LANGS}
    s["by_topic"] = {t: rate([r for r in rows if r.get("topic") == t])
                     for t in sorted({r.get("topic") for r in rows if r["kind"] == "qa"})}
    s["by_fact_kind"] = {t: rate([r for r in rows if r.get("fact_kind") == t]) for t in ("permanent", "versioned", "status")}
    return s


# --------------------------------------------------------------------------- files
# Runtime lookup (hgai11/hgsoft_kb.py): the entity each fact is about and the regexes that name it. Facts that
# share an entity are told apart by their training phrasings ("ask"; the held-out phrasing is never included).
ENTITY = {"hg-meaning": "HG", "hg-slogans": "HGSoft", "hgsoft-doubdu": "HGSoft", "official-vs-unofficial": "HGSoft",
          "history": "HGSoft", "hgai-vs-hgaim": "HGAI", "hgai-project": "HGAI", "casualties-3d": "C:U 3D",
          "hg-os-2-pygame": "HG OS 2", "higraose-vs-g": "HigraOSg"}
ALIASES = {
    "HG": [r"(?<!телефон )(?<!tel[eé]fono )(?<!teléfono )(?<!celular )(?<!s[eé]rie )(?<![A-Za-z])HG(?![A-Za-z])(?!\s*(?:OS|BOT|H(?![A-Za-z])|Plaza|Account|휴대폰|폰|phone|携帯|手机|手機|телефон|tel[eé]fono|celular|소프트|Soft|Company|컴퍼니|사(?![가-힣])))"],
    "HGSoft": [r"HG\s*Soft", r"HG\s*Company", r"HG\s*소프트", r"에이치지\s*소프트", r"HG\s*컴퍼니"],
    "DoubDu": [r"DoubDu", r"덥듀", r"Doubleduo"],
    "HGAI": [r"HGAI(?![A-Za-z])(?!\s*(?:Grow|Meow|API|M\b))"],
    "HGAIM": [r"HGAIM", r"HGAI\s*Meow"],
    "HGAI Grow": [r"HGAI\s*Grow"],
    "HigraOS": [r"Higra\s*OS(?![A-Za-z])"],
    "HigraOSe": [r"Higra\s*OSe(?![A-Za-z])"],
    "HigraOSg": [r"Higra\s*OSg(?![A-Za-z])"],
    "C:U 3D": [r"C\s*:?\s*U\s*3D", r"Casualties[:\s-]*(?:Unknown\s*)?3D"],
    "C:U Mobile": [r"C\s*:\s*U\s*Mobile", r"CU\s*Mobile", r"Casualties[:\s]*(?:Unknown\s*)?Mobile"],
    "HG 휴대폰": [r"HG\s*(?:휴대폰|폰|phone|携帯|手机|手機|телефон|tel[eé]fono|celular)", r"(?:телефон\w*|tel[eé]fono|celular)\s+HG(?![A-Za-z])"],
    "HG OS": [r"HG\s*OS(?!\s*2)(?![A-Za-z])", r"HG\s*OS\s*(?:\+|Advanced)"],
    "HG OS 2": [r"HG\s*OS\s*2"],
    "HG H": [r"HG\s*H(?![A-Za-z])"],
    "Casualties: Discord": [r"Casualties[:\s]*Discord"],
    "EntryMobile": [r"Entry\s*Mobile", r"entry-android-runner"],
}


# The fact a short "what is X?" question about the entity gets (default: the entity's first fact).
PRIMARY = {"HGSoft": "hgsoft-doubdu", "HGAIM": "hgaim-specs", "HGAI": "hgai-vs-hgaim", "HigraOS": "higraos",
           "Gunsaw Mobile": "gunsaw-mobile", "C:U 3D": "cu-3d"}


def _alias_list(name):
    return ALIASES.get(name) or [re.escape(name).replace("\\ ", "\\s*")]


def kb_records():
    facts = []
    for f in FACTS:
        entity = ENTITY.get(f["id"]) or NAME[f["id"]]
        facts.append({"id": f["id"], "topic": f["topic"], "kind": f["kind"], "status": f["status"], "volatility": f["volatility"],
                      "public": True, "checked": CHECKED, "source": f["source"], "keys": f["keys"], "text": f["text"],
                      "formal_ko": f["formal_ko"], "entity": entity, "aliases": _alias_list(entity),
                      "primary": PRIMARY.get(entity, next(x["id"] for x in FACTS if (ENTITY.get(x["id"]) or NAME[x["id"]]) == entity)) == f["id"],
                      "ask": {lg: f["q"][lg][:-1] for lg in LANGS}} | ({"detail_of": f["detail_of"]} if f.get("detail_of") else {}))
    pending = []
    for p in PENDING:
        names = {lg: (p.get("names") or {}).get(lg) or p["name"] for lg in LANGS}
        pending.append({"id": p["id"], "name": p["name"], "names": p.get("names"), "need": p["need"], "checked": CHECKED,
                        "status": "unverified: the model says it does not know", "aliases": p["aliases"] if "aliases" in p else _alias_list(p["name"]),
                        "answer": {lg: UNKNOWN_A[0][lg].format(x=names[lg]) for lg in LANGS}})
    return facts, pending


def write():
    rows = build()
    items = eval_items()
    eval_q = {t.strip() for it in items for t in it["turns"]}
    leak = [r for r in rows for m in r["messages"] if m["role"] == "user" and m["content"].strip() in eval_q]
    if leak:
        raise SystemExit(f"{len(leak)} training dialogues contain an evaluation question, e.g. {leak[0]['messages'][0]['content']!r}")
    fake = [r for r in rows if any(x in m["content"] for m in r["messages"] for x in FAKE_EVAL)]
    if fake:
        raise SystemExit("an evaluation-only invented name is in the training data")
    KB_DIR.mkdir(parents=True, exist_ok=True)
    facts, pending = kb_records()
    for name, recs in (("facts.jsonl", facts), ("pending.jsonl", pending)):
        (KB_DIR / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    EVAL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    from collections import Counter
    st = {"train_rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)), "by_lang": dict(Counter(r["lang"] for r in rows)),
          "by_tone": dict(Counter(r["tones"][0] for r in rows)), "eval_items": len(items),
          "eval_by_kind": dict(Counter(i["kind"] for i in items)), "facts": len(facts), "pending": len(pending),
          "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "eval_sha256": hashlib.sha256(EVAL.read_bytes()).hexdigest()}
    (KB_DIR / "BUILD.json").write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return st

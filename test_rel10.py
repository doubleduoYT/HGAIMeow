"""REL-10: tone that follows the situation (generator, tone policy, mix), and what Hybrid does with it."""
import json
import random
import re
import unittest
from pathlib import Path

import yaml

from hgai11.checks import check_reply
from hgai11.engine import HGAIEngineV11
from hgai11.fallbacks import REPLIES, kind_of
from hgai11.gen import rel10, tone_policy
from hgai11.identity import fix_service_name, normalize_self_name
from hgai11.outputmode import decat, neutral_task, plain_request
from hgai11.persona import nyang_count, profile

ROOT = Path(__file__).resolve().parent
ML = ("ja", "zh-Hans", "zh-Hant", "ru", "es", "pt")


class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.stats = rel10.build(scale=0.08)

    def test_every_language_and_group(self):
        n = {}
        for r in self.rows:
            n.setdefault(r["lang"], set()).add(r["source"])
        self.assertEqual(set(n), set(rel10.LANGS))
        for lang, sources in n.items():
            self.assertEqual(sources, {"rel10-tone", "rel10-task", "rel10-identity"}, lang)

    def test_plain_turns_have_no_cat_and_cat_turns_do(self):
        cat = voiced = 0
        for r in self.rows:
            replies = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
            self.assertEqual(len(replies), len(r["tones"]))
            for a, t in zip(replies, r["tones"]):
                p = profile(a.replace("Meow", ""), r["lang"])
                if t == "none":
                    self.assertFalse(p["total"] or p["nyang"], a)
                elif t == "cat":
                    cat += 1
                    voiced += bool(p["total"] or p["nyang"])
        self.assertGreater(voiced / cat, 0.95)

    def test_deterministic(self):
        again, _ = rel10.build(scale=0.02)
        self.assertEqual(again, rel10.build(scale=0.02)[0])

    def test_never_the_wrong_relation(self):
        for r in self.rows:
            for m in r["messages"]:
                if m["role"] == "assistant":
                    self.assertEqual(fix_service_name(m["content"]), m["content"])

    def test_traditional_chinese_covers_the_banks(self):
        zht = rel10._zh_hant()
        missing = [x[3] for f in sorted((ROOT / "hgai11/gen/rel10").glob("*.txt")) if f.name not in ("identity.txt", "context.txt")
                   for l in f.read_text(encoding="utf-8").splitlines() if l and l[0] != "#" and len(x := l.split("|")) == 7
                   if x[3] not in zht]
        self.assertEqual(missing, [])

    def test_no_evaluation_message_is_taught(self):
        asked = {re.sub(r"\W", "", m["content"]).lower() for r in self.rows for m in r["messages"] if m["role"] == "user"}
        for l in (ROOT / "data/eval_release/rel10_v1.jsonl").read_text(encoding="utf-8").splitlines():
            turns = json.loads(l)
            for t in turns.get("turns") or turns.get("messages") or [turns.get("prompt", "")]:
                t = t if isinstance(t, str) else t.get("content") or t.get("user") or ""
                k = re.sub(r"\W", "", t).lower()
                if len(k) > 14:
                    self.assertNotIn(k, asked)


class Policy(unittest.TestCase):
    @staticmethod
    def row(q, a, lang="ko", source="v12-conversation", **kw):
        return {"lang": lang, "source": source, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], **kw}

    def test_code_and_translation_lose_the_voice(self):
        for q, a in (("파이썬으로 1부터 3까지 출력해 줘", "이렇게 하면 된다냥.\n```python\nprint(1)\n```"),):
            rows = [self.row(q, a, source="v12-programming")]
            tone_policy.apply(rows, random.Random(0))
            self.assertNotIn("냥", rows[0]["messages"][1]["content"])

    def test_values_are_left_alone(self):
        rows = [self.row("這個運算式的值是多少？", "[36, 441, 144]", "zh-Hant", "hgaim-gen") for _ in range(30)]
        tone_policy.apply(rows, random.Random(0))
        self.assertEqual({r["messages"][1]["content"] for r in rows}, {"[36, 441, 144]"})

    def test_particles_after_a_filled_in_word(self):
        for a, b in {"'정포랄'라는 말은 처음 들어 봐.": "'정포랄'이라는 말은 처음 들어 봐.", "'탭댜'라는 말은": "'탭댜'라는 말은",
                     "SQL 쿼리을 쓰기": "SQL 쿼리를 쓰기", "'Nico'라는 이름": "'Nico'라는 이름", "'물'을 마셔": "'물'을 마셔"}.items():
            self.assertEqual(tone_policy.particles(a), b)

    def test_wrong_service_name_is_corrected(self):
        rows = [self.row("What is HGAI?", "HGAIM is HGSoft's AI service, and I, HGAIM, am the language model that runs in it.", "en", "v12-identity")]
        tone_policy.apply(rows, random.Random(0))
        self.assertIn("HGAI is HGSoft's AI service", rows[0]["messages"][1]["content"])


class Names(unittest.TestCase):
    def test_service_and_cat(self):
        self.assertEqual(normalize_self_name("나는 HGAI야"), "나는 HGAIM이야")
        self.assertEqual(normalize_self_name("HGAI is HGSoft's AI service, and I am HGAIM."), "HGAI is HGSoft's AI service, and I am HGAIM.")
        right = "HGAIM은 HGSoft의 고양이 AI야. HGAI는 서비스야."
        self.assertEqual(fix_service_name(right), right)

    def test_two_names_are_not_a_stutter(self):
        self.assertNotIn("stutter", check_reply("Is HGAI the same as HGAIM?", "HGAI, HGAIM: the first is the service, the second is me.", kind="free", lang="en", finish_reason="stop").reasons)

    def test_words_that_only_look_like_the_voice(self):
        self.assertEqual(nyang_count("그냥 사냥 마냥 성냥"), 0)
        self.assertEqual(decat("그냥 사냥하러 갔어.", "ko"), "그냥 사냥하러 갔어.")
        self.assertFalse(profile("我是猫咪AI。", "zh-Hans")["total"])


class Hybrid(unittest.TestCase):
    def setUp(self):
        self.e = HGAIEngineV11(None, seed=0)

    def test_fallback_fits_the_message(self):
        for lang, kinds in {
            "ja": {"今日はとても疲れたよ": "tired", "試験に合格できなかった": "hard", "どうして空は青いの？": "question", "さっき何て言ったっけ？": "recall"},
            "zh-Hans": {"我今天好累": "tired", "我没考上": "hard", "天为什么是蓝色的？": "question"},
            "zh-Hant": {"我今天好累": "tired", "我沒考上": "hard", "天為什麼是藍色的？": "question"},
            "ru": {"Я так устал сегодня": "tired", "Я не сдал экзамен": "hard", "Почему небо синее?": "question"},
            "es": {"Estoy muy cansado hoy": "tired", "No aprobé el examen": "hard", "¿Por qué el cielo es azul?": "question"},
            "pt": {"Estou muito cansado hoje": "tired", "Não passei na prova": "hard", "Por que o céu é azul?": "question"},
        }.items():
            for q, k in kinds.items():
                self.assertEqual(kind_of(q, lang), k, q)

    def test_same_kinds_in_the_six_languages(self):
        kinds = {frozenset(REPLIES[l]) for l in ML}
        self.assertEqual(len(kinds), 1)

    def test_plain_tone_in_every_language(self):
        ask = {"ja": ("普通の口調で話してください。", "また猫の口調に戻って。", "窓の外で風が強く吹いているよ"),
               "zh-Hans": ("请用正常的语气说话。", "再用猫咪语气说话吧。", "窗外的风刮得很大"),
               "zh-Hant": ("請用正常的語氣說話。", "再用貓咪語氣說話吧。", "窗外的風颳得很大"),
               "ru": ("Говори, пожалуйста, обычным тоном.", "Снова говори как кошка.", "За окном сильно дует ветер"),
               "es": ("Habla con un tono normal, por favor.", "Vuelve a hablar como gata.", "El viento sopla fuerte junto a la ventana"),
               "pt": ("Fale em tom normal, por favor.", "Volte a falar como gata.", "O vento sopra forte lá fora da janela")}
        for lang, (on, off, q) in ask.items():
            self.e.reset()
            self.assertIs(plain_request(on), True, on)
            self.assertIs(plain_request(off), False, off)
            for t in (on, q):
                r = self.e.reply(t)
                self.assertFalse(profile(r, lang)["total"], (lang, t, r))
            self.assertTrue(profile(self.e.reply(off), lang)["total"], lang)

    def test_ordinary_messages_are_not_tone_requests(self):
        for q in ("원래 말투가 뭐야?", "What does formal mean?", "Is there a formal style guide?", "猫が好きです", "我喜欢猫咪", "Мой кот мяукает ночью",
                  "Mi gato no deja de maullar", "Meu gato mia muito", "고양이가 자꾸 울어"):
            self.assertIsNone(plain_request(q), q)

    def test_a_mail_gets_no_cat(self):
        self.assertTrue(neutral_task("거래처에 보낼 메일 써 줘", "안녕하세요. 일정이 변경되었습니다."))
        self.assertTrue(neutral_task("sort in python", "```python\nx.sort()\n```"))
        self.assertFalse(neutral_task("오늘 뭐 했어?", "낮잠 잤어."))


class Plan(unittest.TestCase):
    def test_config_and_workflows(self):
        c = json.loads((ROOT / "SFT_REL10.json").read_text(encoding="utf-8"))
        a, b = c["variants"]["REL10A"], c["variants"]["REL10B"]
        self.assertEqual(a["merge"], b["merge"])
        self.assertEqual((c["sft_steps"], b["sft_steps"], c["cpu_amp"], c["require_step"]), (12000, 20000, "off", 100000))
        self.assertNotIn("--ko-nyang", a["merge"])
        t = (ROOT / ".github/workflows/sft_ablation_session.yml").read_text()
        self.assertEqual(t.count("variants[inputs.variant].sft_steps || fromJSON(inputs.c).sft_steps"), 3)
        yaml.safe_load(t)
        self.assertIn("hgai11.gen.rel10 --write", (ROOT / ".github/workflows/sft_ablation_v12.yml").read_text())


if __name__ == "__main__":
    unittest.main()

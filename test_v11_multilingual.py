"""Multilingual profile: language detection, data filters, tokenizer audit,
dataset fetching (offline, with a fake Hugging Face), SFT caps and engine routing.

    python3 -m unittest test_v11_multilingual
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from hgai11 import dataprep, langs  # noqa: E402

SAMPLES = {
    "ko": ["안녕하세요, 저는 작은 고양이 비서예요.", "오늘 날씨가 정말 좋네요. 산책 가고 싶어요."],
    "en": ["Hello, I am a small cat assistant.", "The weather is lovely today, let's go for a walk."],
    "ja": ["こんにちは、私は小さな猫のアシスタントです。", "今日はとてもいい天気ですね。散歩に行きたいです。"],
    "zh-Hans": ["你好，我是一个小小的猫咪助手。", "今天天气很好，我们去公园散步吧。"],
    "zh-Hant": ["你好，我是一個小小的貓咪助手。", "今天天氣很好，我們去公園散步吧。"],
    "ru": ["Привет, я маленький кошачий помощник.", "Сегодня отличная погода, пойдём гулять."],
    "es": ["Hola, soy un pequeño asistente gato.", "Hoy hace muy buen tiempo, vamos a pasear."],
    "pt": ["Olá, eu sou um pequeno assistente gato.", "Hoje o tempo está ótimo, vamos passear."],
}


class LangTest(unittest.TestCase):
    def test_detect_each_language(self):
        for lang, texts in SAMPLES.items():
            for t in texts:
                self.assertEqual(langs.detect_lang(t), lang, t)

    def test_mixed_script_names(self):
        self.assertEqual(langs.detect_lang("我叫 HGAIM，是 Doubleduo（덥듀）做的。"), "zh-Hans")
        self.assertEqual(langs.detect_lang("Me llamo HGAIM y me creó Doubleduo (덥듀)."), "es")

    def test_cat_style_once(self):
        self.assertEqual(langs.cat_style("よろしくお願いします。", "ja"), "よろしくお願いしますにゃ。")
        once = langs.cat_style("Рада познакомиться!", "ru")
        self.assertEqual(langs.cat_style(once, "ru"), once)
        self.assertEqual(langs.cat_style("Hello.", "en"), "Hello.")  # en/ko styles stay with their own code

    def test_every_language_has_prompts(self):
        for lang in langs.LANGS:
            self.assertIn(lang, langs.UNKNOWN)
            if lang not in ("ko", "en"):
                self.assertIn(lang, langs.SYSTEM)
                self.assertIn(lang, langs.LIMITED)


class DataprepTest(unittest.TestCase):
    def test_pii(self):
        self.assertIn("email", dataprep.pii_kinds("메일은 cat@example.com 이야"))
        self.assertIn("phone", dataprep.pii_kinds("call 010-1234-5678"))
        self.assertNotIn("@", dataprep.mask_pii("mail cat@example.com now"))
        self.assertEqual(dataprep.pii_kinds("1 + 2 = 3"), [])

    def test_truncation(self):
        self.assertIn("truncated", dataprep.truncation_reasons("```python\nprint(1)\n"))
        cut = "This answer keeps going and going about the history of the city and then it stops in the middle of"
        self.assertIn("truncated", dataprep.truncation_reasons(cut))
        self.assertEqual(dataprep.truncation_reasons("고양이는 상자를 좋아해요. 좁은 곳이 안전하다고 느끼거든요."), [])

    def test_quality_and_language(self):
        self.assertIn("repetitive", dataprep.quality_reasons("좋아 " * 80, kind="reply"))
        self.assertEqual(dataprep.language_reasons("This is clearly an English sentence.", "en"), [])
        self.assertEqual(dataprep.language_reasons("Это русское предложение.", "en"), ["wrong_language"])
        self.assertEqual(dataprep.language_reasons("12 × 7 = 84", "ja"), [])

    def test_sft_reasons_context(self):
        msgs = [{"role": "user", "content": "위 글을 요약해 줘"}, {"role": "assistant", "content": "알겠어요. 요약하면 고양이는 귀엽다는 내용이에요."}]
        self.assertIn("missing_context", dataprep.sft_reasons(msgs, None, "ko"))
        self.assertEqual(dataprep.sft_reasons(msgs, "- 고양이는 귀엽다.", "ko"), [])

    def test_minhash(self):
        d = dataprep.MinHashDedup()
        a = "Cats like boxes because small spaces feel safe and warm to them, and they can watch everything."
        self.assertIsNone(d.add(a))
        self.assertEqual(d.add(a.upper()), "duplicate")
        self.assertEqual(d.add(a.replace("warm", "cosy")), "near_duplicate")
        self.assertIsNone(d.add("Python lists keep items in order and you can append to them at any time."))

    def test_overlap(self):
        idx = dataprep.OverlapIndex()
        idx.add("고양이는 왜 상자를 좋아할까요? 좁은 공간이 안전하게 느껴지기 때문이에요. 그래서 자주 들어가요.")
        idx.add("너 이름이 뭐야?")
        self.assertTrue(idx.hits("질문: 좁은 공간이 안전하게 느껴지기 때문이에요 그래서 자주 들어가요 라고 했다"))
        self.assertTrue(idx.hits("Q. 너 이름이 뭐야? 알려줘"))
        self.assertFalse(idx.hits("완전히 다른 문장으로 이루어진 글입니다."))


class TokAuditTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "sentencepiece not installed")
    def test_audit_detects_weak_language(self):
        import sentencepiece as spm
        from hgai11 import tokaudit
        from hgai11.tokenizer import Tokenizer
        d = tempfile.mkdtemp()
        try:
            text = Path(d) / "t.txt"
            text.write_text("\n".join(SAMPLES["ko"] * 50 + SAMPLES["en"] * 50), encoding="utf-8")
            spm.SentencePieceTrainer.train(input=str(text), model_prefix=str(Path(d) / "m"), vocab_size=400, hard_vocab_limit=False,
                                           byte_fallback=True, character_coverage=1.0, model_type="unigram", minloglevel=2)
            tok = Tokenizer(str(Path(d) / "m.model"))
            rep = tokaudit.audit(tok, {"ko": SAMPLES["ko"], "zh-Hans": SAMPLES["zh-Hans"]})
            info = tokaudit.tokenizer_info(tok)
            self.assertTrue(info["byte_fallback"])
            self.assertEqual(rep["languages"]["ko"]["unk_share"], 0.0)
            self.assertGreater(rep["languages"]["zh-Hans"]["byte_token_share"], 0.3)
            v = tokaudit.verdict(rep)
            self.assertEqual(v["zh-Hans"], "weak")
        finally:
            shutil.rmtree(d)


# ---------------------------------------------------------------- fetch with a fake Hub

def _fake_hf(rows, info, configs):
    ds = types.ModuleType("datasets")

    def load_dataset(hf_id, name=None, split="train", streaming=False):
        key = hf_id + ("/" + name if name else "")
        if key not in rows:
            raise FileNotFoundError(key)
        return iter(rows[key]) if streaming else list(rows[key])
    ds.load_dataset = load_dataset
    ds.get_dataset_config_names = lambda hf_id: configs.get(hf_id, [])
    hub = types.ModuleType("huggingface_hub")

    class Info:
        def __init__(self, d):
            self.card_data, self.gated, self.last_modified = {"license": d["license"]}, d.get("gated", False), ""

    class HfApi:
        def dataset_info(self, hf_id):
            if hf_id not in info:
                raise RuntimeError("404 not found")
            if info[hf_id].get("gated") and not os.environ.get("HF_TOKEN"):
                raise RuntimeError("401 gated dataset")
            return Info(info[hf_id])
    hub.HfApi = HfApi

    def hf_hub_download(repo_id, filename, repo_type=None):
        p = Path(tempfile.mkdtemp()) / "README.md"
        p.write_text(info[repo_id].get("card", ""), encoding="utf-8")
        return str(p)
    hub.hf_hub_download = hf_hub_download
    return ds, hub


_REPLIES = {}


def _web_doc(lang, i):
    """A distinct document per i, built from the hand-written replies of that language."""
    import random
    if not _REPLIES:
        for line in (BASE / "data/ml/dialogues_ml.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["category"] != "switch":
                _REPLIES.setdefault(r["lang"], []).extend(m["content"] for m in r["messages"] if m["role"] == "assistant")
    pool = sorted(set(_REPLIES[lang]))
    return {"text": " ".join(random.Random(f"{lang}{i}").sample(pool, 10)), "url": f"https://example.org/{lang}/{i}"}


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "data/sources").mkdir(parents=True)
        shutil.copy(BASE / "data/sources/registry.json", self.tmp / "data/sources/registry.json")
        aya = []
        for lang, code in (("ko", "kor"), ("ja", "jpn"), ("ru", "rus"), ("es", "spa"), ("zh-Hant", "zho")):
            for i, t in enumerate(SAMPLES[lang] * 3):
                aya.append({"inputs": f"{t} ({i})", "targets": SAMPLES[lang][(i + 1) % 2] + f" {i}",
                            "language_code": code, "annotation_type": "original-annotations"})
        aya.append({"inputs": "Bonjour", "targets": "Salut, ça va ?", "language_code": "fra"})
        aya.append({"inputs": "연락처 알려줘", "targets": "제 메일은 cat@example.com 이에요.", "language_code": "kor"})
        kullm = [{"id": f"dolly_{i}", "instruction": f"고양이에 대해 {i}가지 알려줘", "input": "",
                  "output": f"고양이는 {i}번째로 상자를 좋아해요. 좁은 곳이 안전하다고 느끼거든요."} for i in range(4)]
        kullm += [{"id": f"vicuna_{i}", "instruction": "질문", "input": "", "output": "대답이에요."} for i in range(3)]
        web = {f"HuggingFaceFW/fineweb-2/{c}": [_web_doc(l, i) for i in range(6)]
               for c, l in (("kor_Hang", "ko"), ("jpn_Jpan", "ja"), ("rus_Cyrl", "ru"), ("spa_Latn", "es"),
                            ("por_Latn", "pt"))}
        web["HuggingFaceFW/fineweb-2/cmn_Hani"] = [_web_doc("zh-Hans", i) for i in range(4)] + \
            [_web_doc("zh-Hant", i) for i in range(4)]
        web["HuggingFaceFW/fineweb-2/kor_Hang"].append({"text": "로그인 | 회원가입 | 쿠키 정책\n" * 20, "url": ""})
        web["epfml/FineWeb2-HQ/jpn_Jpan"] = [_web_doc("ja", i) for i in range(3)]  # duplicates of fineweb2
        web["HuggingFaceFW/fineweb/sample-10BT"] = [_web_doc("en", i) for i in range(5)]
        self.rows = {"CohereLabs/aya_dataset": aya, "nlpai-lab/kullm-v2": kullm, **web}
        self.info = {"CohereLabs/aya_dataset": {"license": "apache-2.0"},
                     "nlpai-lab/kullm-v2": {"license": "apache-2.0", "card": "translated with DeepL; GPT4ALL, Vicuna, Dolly"},
                     "HuggingFaceFW/fineweb-2": {"license": "odc-by"}, "epfml/FineWeb2-HQ": {"license": "odc-by"},
                     "HuggingFaceFW/fineweb": {"license": "odc-by"},
                     "nlpai-lab/databricks-dolly-15k-ko": {"license": "cc-by-sa-3.0", "gated": True},
                     "OpenAssistant/oasst2": {"license": "apache-2.0"}}
        self.configs = {"HuggingFaceFW/fineweb-2": ["kor_Hang", "jpn_Jpan", "cmn_Hani", "rus_Cyrl", "spa_Latn", "por_Latn"],
                        "epfml/FineWeb2-HQ": ["jpn_Jpan", "rus_Cyrl"], "HuggingFaceFW/fineweb": ["sample-10BT"]}
        ds, hub = _fake_hf(self.rows, self.info, self.configs)
        self._saved = {k: sys.modules.get(k) for k in ("datasets", "huggingface_hub")}
        sys.modules["datasets"], sys.modules["huggingface_hub"] = ds, hub
        spec = importlib.util.spec_from_file_location("fetch_open_datasets", BASE / "scripts/fetch_open_datasets.py")
        self.fetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.fetch)
        self.fetch.BASE = self.tmp
        # Sources outside the Hub (Tatoeba, kaikki, Gutenberg, ...) are not reachable here:
        # their probes answer "unreachable" without the network.
        import extra_sources
        self._head = extra_sources.head_ok
        extra_sources.head_ok = lambda u: {"error": "offline test"}
        self._token = os.environ.pop("HF_TOKEN", None)

    def tearDown(self):
        import extra_sources
        extra_sources.head_ok = self._head
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        if self._token is not None:
            os.environ["HF_TOKEN"] = self._token
        shutil.rmtree(self.tmp)

    def test_pi_ml_fetch(self):
        rep = self.fetch.main(["--profile", "pi-ml", "--skip", "dolly_en", "oasst2", "oasst2_ml", "mbpp"])
        d = rep["datasets"]
        self.assertEqual(d["dolly_ko"]["status"], "skipped")
        self.assertIn("HF_TOKEN", d["dolly_ko"]["reason"])
        aya = d["aya"]
        self.assertEqual(aya["status"], "ok")
        self.assertNotIn("fra", json.dumps(aya["filter"]["kept"]))
        self.assertIn("pii", aya["filter"]["dropped"])
        self.assertIn("zh-Hant", aya["filter"]["kept"])
        kullm = d["kullm_v2_dolly"]
        self.assertEqual(kullm["status"], "ok")
        self.assertEqual(kullm["id_prefixes_seen"], {"dolly": 4, "vicuna": 3})
        self.assertIn("deepl", kullm["probe"]["card_mentions"])
        rows = [json.loads(l) for l in (self.tmp / "data/external_ml/kullm_v2_dolly.jsonl").read_text().splitlines()]
        self.assertTrue(all(r["orig_id"].startswith("dolly") for r in rows))
        fw = d["fineweb2"]
        self.assertEqual(fw["status"], "ok")
        self.assertTrue({"boilerplate", "repetitive"} & set(fw["filter"]["dropped"]))
        self.assertGreater(fw["filter"]["kept"].get("zh-Hant", 0), 0)
        self.assertGreater(fw["filter"]["kept"].get("zh-Hans", 0), 0)
        hq = d["fineweb2_hq"]
        # Korean is missing from the HQ set; Japanese docs repeat fineweb2 and are removed as duplicates.
        self.assertEqual(hq["probe"]["configs_missing"][0], "cmn_Hani")
        self.assertIn("kor_Hang", hq["probe"]["configs_missing"])
        self.assertEqual(hq["status"], "skipped")
        self.assertIn("duplicate", hq["reason"])
        self.assertTrue((self.tmp / "data/external_pretrain/fineweb2.jsonl").exists())
        self.assertFalse((self.tmp / "data/external/aya.jsonl").exists())  # pi profile data untouched
        man = json.loads((self.tmp / "data/external_ml/MANIFEST.json").read_text())
        self.assertIn("aya", man)

    def test_eval_prompts_never_fetched(self):
        from hgai11.evalsets import ml_eval
        q = ml_eval()[0]["prompt"]
        self.rows["CohereLabs/aya_dataset"].append(
            {"inputs": q, "targets": "제 이름은 HGAIM이에요. 반가워요.", "language_code": "kor"})
        rep = self.fetch.main(["--profile", "pi-ml", "--only", "aya"])
        self.assertEqual(rep["datasets"]["aya"]["filter"]["dropped"].get("overlaps_eval"), 1)

    def test_probe_only(self):
        rep = self.fetch.main(["--profile", "pi-ml", "--probe", "--report", str(self.tmp / "probe.json")])
        self.assertFalse(rep["datasets"]["dolly_ko"]["usable"])
        self.assertTrue(rep["datasets"]["aya"]["usable"])
        self.assertFalse(any(self.tmp.glob("data/external*/*.jsonl")))

    def test_license_mismatch_skips(self):
        self.info["CohereLabs/aya_dataset"]["license"] = "cc-by-nc-4.0"
        rep = self.fetch.main(["--profile", "pi-ml", "--only", "aya"])
        self.assertEqual(rep["datasets"]["aya"]["status"], "skipped")
        self.assertIn("license", rep["datasets"]["aya"]["reason"])


class RoutingTest(unittest.TestCase):
    """ko/en questions must stay on the existing path; other languages get their own."""

    def test_ko_en_never_routed(self):
        from hgai11.evalsets import FREE_PROMPTS_EN, FREE_PROMPTS_KO, regression_questions
        for q in FREE_PROMPTS_KO + FREE_PROMPTS_EN + regression_questions():
            self.assertIsNone(langs.route_lang(q), q)

    def test_other_languages_routed(self):
        from hgai11.evalsets import ml_eval
        rows = [r for r in ml_eval() if r["lang"] not in ("ko", "en")]
        routed = sum(langs.route_lang(r["prompt"]) is not None for r in rows)
        self.assertGreaterEqual(routed / len(rows), 0.8)

    def test_engine_answers_in_the_asked_language(self):
        from hgai11.engine import HGAIEngineV11
        e = HGAIEngineV11(None, seed=1)
        for q, lang in (("あなたは誰？", "ja"), ("你叫什么名字？", "zh-Hans"), ("你是誰？", "zh-Hant"),
                        ("Кто ты?", "ru"), ("¿Cómo te llamas?", "es"), ("Qual é o seu nome?", "pt"),
                        ("今日の天気は？", "ja")):
            tr = {}
            a = e.reply(q, trace=tr)
            self.assertEqual(tr.get("lang"), lang, q)
            self.assertNotRegex(a, "[가-힣]{3}냥", q)  # never the Korean v10 fallback
            self.assertTrue(langs.detect_lang(a.replace("덥듀", "")) in (lang, "zh-Hans", "zh-Hant") or lang == "pt", a)
        tr = {}
        self.assertIn("84", e.reply("12 × 7は？", trace=tr))
        self.assertEqual(tr["route"], "rule")

    def test_checks_language_for_other_languages(self):
        from hgai11.checks import language_reasons
        self.assertEqual(language_reasons("わたしはHGAIです。よろしくお願いします。", "あなたは誰？"), [])
        self.assertEqual(language_reasons("나는 HGAI야. 반가워.", "あなたは誰？"), ["language_mismatch"])
        self.assertEqual(language_reasons("나는 고양이야", "너는 누구야?"), [])  # ko path unchanged


class MixCapTest(unittest.TestCase):
    def test_cap_shares_redistributes(self):
        from hgai11.sft_data import cap_shares
        w = cap_shares({"a": 0.5, "b": 0.3, "c": 0.2}, {"a": 0.1})
        self.assertAlmostEqual(w["a"], 0.1)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertAlmostEqual(w["b"] / w["c"], 1.5)

    def test_eight_times_cap_kept(self):
        from hgai11.sft_data import mix_weights
        train = [{"source": "dialogue"}] * 990 + [{"source": "external-ko"}] * 10
        w = mix_weights(train, {"dialogue": 0.5, "external-ko": 0.5})
        self.assertLessEqual(w["external-ko"], 8 * 10 / 1000 + 1e-4)

    def test_family_of_new_languages(self):
        from hgai11.sft_data import family_of
        self.assertEqual(family_of("external-ja"), "external-ja")
        self.assertEqual(family_of("external-ko"), "external-ko")
        self.assertEqual(family_of("hgaim-ml"), "hgaim-ml")

    def test_pi_profile_has_no_ml_data(self):
        from hgai11.sft_data import build_sft
        train, val, stats = build_sft()
        self.assertNotIn("hgaim-ml", stats)
        self.assertTrue(all(e.get("lang") in ("ko", "en") for e in train))

    def test_eval_prompts_removed(self):
        from hgai11.evalsets import neural_eval_prompts
        from hgai11.sft_data import build_sft
        from hgai11.dataprep import OverlapIndex
        train, val, stats = build_sft(profile="pi-ml")
        idx = OverlapIndex()
        for t in neural_eval_prompts():
            idx.add(t)
        self.assertFalse(any(idx.hits(m["content"]) for e in train + val for m in e["messages"] if m["role"] == "user"))
        self.assertIn("hgaim-ml", stats)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("sentencepiece"), "needs torch")
class TrainMlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sentencepiece as spm
        cls.d = Path(tempfile.mkdtemp())
        text = cls.d / "t.txt"
        lines = [t for v in SAMPLES.values() for t in v] * 20
        text.write_text("\n".join(lines), encoding="utf-8")
        from hgai11.tokenizer import SPECIAL_TOKENS
        spm.SentencePieceTrainer.train(input=str(text), model_prefix=str(cls.d / "m"), vocab_size=600,
                                       byte_fallback=True, character_coverage=1.0, hard_vocab_limit=False,
                                       user_defined_symbols=SPECIAL_TOKENS, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
                                       minloglevel=2)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d)

    def test_pack_counts_languages_and_training_logs_them(self):
        from hgai11.corpus import pack_tokens
        from hgai11.tokenizer import Tokenizer
        from hgai11.train import TrainArgs, train
        tok = Tokenizer(self.d / "m.model")
        docs = [(" ".join(SAMPLES[l] * 6) + f" {i}", l) for i in range(30) for l in ("ko", "ja", "ru")]
        meta = pack_tokens(tok, docs, self.d / "p", val_every=5)
        self.assertEqual(set(meta["tokens_by_lang"]["train"]), {"ko", "ja", "ru"})
        self.assertTrue((self.d / "p.train.lang.bin").exists())
        self.assertTrue((self.d / "p.val.texts.jsonl").exists())
        res = train(TrainArgs(mode="pretrain", out=str(self.d / "pre.pt"), tokenizer=str(self.d / "m.model"),
                              data=str(self.d / "p"), preset="tiny", steps=3, batch_size=2, block_size=32,
                              eval_every=3, eval_batches=1, device="cpu"), status=lambda *_: None)
        import torch
        ck = torch.load(self.d / "pre.last.pt", weights_only=False)
        self.assertEqual(sum(ck["tokens_by_lang"].values()), 3 * 2 * 32)
        self.assertEqual(res["step"], 3)

    def test_tokenizer_guard(self):
        from hgai11.corpus import pack_tokens
        from hgai11.tokenizer import Tokenizer
        from hgai11.train import check_tokenizer
        tok = Tokenizer(self.d / "m.model")
        pack_tokens(tok, [("안녕하세요 반가워요", "ko")] * 3, self.d / "g", val_every=0)
        check_tokenizer(self.d / "g.meta.json", tok)
        meta = json.loads((self.d / "g.meta.json").read_text())
        meta["tokenizer_sha256"] = "0" * 64
        (self.d / "g.meta.json").write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            check_tokenizer(self.d / "g.meta.json", tok)

    def test_sft_epoch_cap(self):
        from hgai11.tokenizer import Tokenizer
        from hgai11.train import SFTData
        tok = Tokenizer(self.d / "m.model")
        sft = self.d / "sft"
        sft.mkdir(exist_ok=True)
        rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": f"Hello {i}."}],
                 "source": "dialogue", "family": "dialogue", "lang": "en"} for i in range(5)]
        rows += [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": f"Привет {i}."}],
                  "source": "external-ru", "family": "external-ru", "lang": "ru"} for i in range(200)]
        (sft / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        (sft / "mix.json").write_text(json.dumps({"dialogue": 0.5, "external-ru": 0.5}))
        d = SFTData(sft, tok, 64, planned_samples=600, max_epochs=4)
        self.assertLessEqual(d.mix_report["dialogue"]["expected_epochs"], 4.0 + 1e-6)
        self.assertGreater(d.mix_report["external-ru"]["weight"], 0.9)
        free = SFTData(sft, tok, 64)
        fams, w, _ = free.mix
        self.assertAlmostEqual(float(w[fams.index("dialogue")]), 0.5)


if __name__ == "__main__":
    unittest.main()

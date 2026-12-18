#!/usr/bin/env python3
"""HGAI v11 unit tests (CPU, a few seconds). Needs torch + sentencepiece."""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from hgai11.chat_format import encode_dialogue, to_training_example
from hgai11.corpus import clean_wikitext, local_documents, pack_tokens
from hgai11.model import HGAILM, KVCache, ModelConfig
from hgai11.sft_data import build_sft, write_jsonl
from hgai11.tokenizer import SPECIAL_TOKENS, Tokenizer, train_tokenizer

TMP = Path(tempfile.mkdtemp(prefix="hgai11_test_"))


def setUpModule():
    global TOK
    train, val, _ = build_sft(seed=1)
    write_jsonl(train, TMP / "sft" / "train.jsonl")
    write_jsonl(val, TMP / "sft" / "val.jsonl")
    docs = list(local_documents())
    texts = docs + ["\n".join(m["content"] for m in r["messages"]) for r in train[:800]]
    TOK = Tokenizer(train_tokenizer(texts, TMP / "spm", vocab_size=1500))
    pack_tokens(TOK, docs, TMP / "pre", val_every=10)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def tiny_model(vocab, block=128):
    torch.manual_seed(0)
    return HGAILM(ModelConfig(vocab_size=vocab, block_size=block, n_embd=64, n_head=4, n_layer=2, ffn_hidden=128))


class TokenizerTests(unittest.TestCase):
    def test_roundtrip_and_specials(self):
        text = "고양이는 상자를 좋아한다냥 Gunsaw 123"
        self.assertEqual(TOK.decode(TOK.encode(text)), text)
        for t in SPECIAL_TOKENS:
            self.assertEqual(TOK.encode(t)[-1], TOK.token(t), t)  # atomic piece
        self.assertNotIn(1, TOK.encode("뷁똠𝄞"))  # byte fallback, never <unk>


class ModelTests(unittest.TestCase):
    def test_kv_cache_matches_full_forward(self):
        m = tiny_model(TOK.vocab_size).eval()
        ids = torch.randint(0, TOK.vocab_size, (1, 20))
        full, _ = m(ids, targets=torch.zeros_like(ids))
        cache = KVCache(2)
        m(ids[:, :12], cache=cache)
        steps = [m(ids[:, i:i + 1], cache=cache)[0][0, -1] for i in range(12, 20)]
        for i, logits in enumerate(steps):
            self.assertTrue(torch.allclose(full[0, 12 + i], logits, atol=1e-4))
        # multi-token chunk with an existing cache uses an explicit mask
        cache = KVCache(2)
        m(ids[:, :10], cache=cache)
        chunk = m(ids[:, 10:20], cache=cache)[0]
        self.assertTrue(torch.allclose(full[0, 19], chunk[0, -1], atol=1e-4))

    def test_block_size_guard(self):
        m = tiny_model(TOK.vocab_size, block=16)
        with self.assertRaises(ValueError):
            m(torch.zeros(1, 17, dtype=torch.long))


class ChatFormatTests(unittest.TestCase):
    def test_only_assistant_tokens_are_trained(self):
        msgs = [{"role": "user", "content": "안녕"}, {"role": "assistant", "content": "안녕이다냥"},
                {"role": "user", "content": "뭐 해?"}, {"role": "assistant", "content": "놀고 있다냥"}]
        toks, mask = encode_dialogue(TOK, msgs, context="[X] 참고")
        trained = TOK.decode([t for t, m in zip(toks, mask) if m])
        self.assertIn("안녕이다냥", trained)
        self.assertIn("놀고 있다냥", trained)
        self.assertNotIn("뭐 해", trained)
        self.assertNotIn("참고", trained)
        x, y = to_training_example(toks, mask)
        self.assertEqual(len(x), len(y))
        self.assertEqual(y[-1], TOK.end)

    def test_generation_prompt_and_truncation(self):
        msgs = []
        for i in range(30):
            msgs += [{"role": "user", "content": f"질문 {i} " * 5}, {"role": "assistant", "content": f"답 {i} " * 5}]
        msgs.append({"role": "user", "content": "마지막 질문"})
        toks, _ = encode_dialogue(TOK, msgs, block_size=120, add_generation_prompt=True)
        self.assertLessEqual(len(toks), 120)
        self.assertEqual(toks[-1], TOK.token("<|assistant|>"))
        self.assertEqual(toks[0], TOK.token("<|system|>"))
        self.assertIn("마지막 질문", TOK.decode(toks))


class DataTests(unittest.TestCase):
    def test_sft_has_no_arithmetic_and_no_val_leak(self):
        train, val, stats = build_sft(seed=3)
        self.assertFalse([e for e in train if e["messages"][-1]["content"].startswith("계산하면")])
        tg = {e["group"] for e in train if e["source"] in ("legacy", "concept", "dialogue")}
        self.assertTrue(val)
        self.assertFalse(tg & {e["group"] for e in val})
        for key in ("game-grounded", "abstain", "dialogue", "stitched"):
            self.assertGreater(stats.get(key, 0), 0, key)

    def test_grounded_examples_contain_answer_card_and_distractors(self):
        train, _, _ = build_sft(seed=3)
        g = [e for e in train if e["source"] == "game-grounded"]
        for e in g[:50]:
            self.assertGreaterEqual(e["context"].count("\n"), 2)

    def test_wiki_dump_stream(self):
        import bz2
        from hgai11.corpus import iter_wiki_dump
        body = "고양이는 오랫동안 사람과 함께 살아온 작은 육식 동물로, 유연한 몸과 날카로운 감각을 가지고 있다. " * 4
        xml = f"""<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
<page><title>고양이</title><ns>0</ns><revision><text>{body}</text></revision></page>
<page><title>괭이</title><ns>0</ns><revision><text>#넘겨주기 [[고양이]]</text></revision></page>
<page><title>틀:x</title><ns>10</ns><revision><text>{body}</text></revision></page>
</mediawiki>"""
        path = TMP / "mini.xml.bz2"
        path.write_bytes(bz2.compress(xml.encode("utf-8")))
        docs = list(iter_wiki_dump(path))
        self.assertEqual(len(docs), 1)
        self.assertTrue(docs[0].startswith("고양이\n"))

    def test_clean_wikitext(self):
        raw = ("'''고양이'''는 {{틀|x}} [[식육목|식육목]]에 속하는 포유류로, 사람과 오래 함께 살아온 동물이다.<ref>출처</ref> "
               "고양이는 유연한 몸과 날카로운 발톱을 가지고 있다.\n== 각주 ==\n무시")
        out = clean_wikitext(raw)
        self.assertIn("고양이는 식육목에 속하는", out)
        self.assertNotIn("{{", out)
        self.assertNotIn("출처", out)
        self.assertNotIn("무시", out)


class TrainEngineTests(unittest.TestCase):
    def test_lr_continuation_segment(self):
        from hgai11.train import TrainArgs, lr_at
        a = TrainArgs(mode="pretrain", out="x", lr=1e-3, warmup=10, min_lr_ratio=0.1)
        self.assertAlmostEqual(lr_at(99, a, 100), 1e-4, places=6)        # end of the first plan
        # extended to 200 without a segment: jumps back into the middle of the cosine
        self.assertGreater(lr_at(100, a, 200), 5e-4)
        # with a segment: short re-warmup, then a full cosine over the new steps only
        self.assertAlmostEqual(lr_at(100, a, 200, seg_start=100), 1e-4, places=6)
        self.assertAlmostEqual(lr_at(110, a, 200, seg_start=100), 1e-3, places=6)
        self.assertAlmostEqual(lr_at(200, a, 200, seg_start=100), 1e-4, places=6)

    def test_pretrain_resume_sft_engine_quantize(self):
        from hgai11.engine import HGAIEngineV11
        from hgai11.quantize import export_fp16, quantize_int8
        from hgai11.train import TrainArgs, load_checkpoint, train

        common = dict(tokenizer=str(TMP / "spm.model"), preset="tiny", block_size=64, batch_size=4,
                      eval_every=2, eval_batches=1, warmup=2, threads=2)
        pre = TMP / "pre.pt"
        r1 = train(TrainArgs(mode="pretrain", data=str(TMP / "pre"), out=str(pre), steps=4, **common), status=lambda *_: None)
        self.assertEqual(r1["step"], 4)
        r2 = train(TrainArgs(mode="pretrain", data=str(TMP / "pre"), out=str(pre), steps=2, resume=True, **common),
                   status=lambda *_: None)
        self.assertEqual(r2["step"], 6)
        self.assertEqual(load_checkpoint(pre.with_name("pre.last.pt"))[2]["lr_seg_start"], 4)

        r_amp = train(TrainArgs(mode="pretrain", data=str(TMP / "pre"), out=str(TMP / "amp.pt"), steps=2, cpu_amp="bf16",
                                **common), status=lambda *_: None)
        self.assertTrue(math.isfinite(r_amp["last_loss"]))   # bf16 autocast on CPU trains with fp32 weights
        self.assertEqual(next(load_checkpoint(TMP / "amp.pt")[0].parameters()).dtype, torch.float32)
        # A finished plan extended on a different corpus: the old best_val belongs to another
        # validation set and must not block the best-model file from updating.
        other = TMP / "other"
        for suf in ("train.bin", "val.bin", "meta.json", "train.lang.bin"):
            src = Path(f"{TMP / 'pre'}.{suf}")
            if src.exists():
                data = src.read_bytes()
                if suf == "val.bin":
                    data = data[2:] + data[:2]
                Path(f"{other}.{suf}").write_bytes(data)
        ck_before = load_checkpoint(pre.with_name("pre.last.pt"))[2]
        logs = []
        old_best = load_checkpoint(pre)[2]
        hold = TMP / "hold.pt"
        shutil.copy(pre.with_name("pre.last.pt"), hold.with_name("hold.last.pt"))
        shutil.copy(pre, hold)
        ck_hold = torch.load(hold.with_name("hold.last.pt"), weights_only=False)
        ck_hold["best_val"] = -1.0          # unbeatable on the old data
        torch.save(ck_hold, hold.with_name("hold.last.pt"))
        train(TrainArgs(mode="pretrain", data=str(other), out=str(hold), steps=2, resume=True, **common),
              status=logs.append)
        self.assertTrue(any("best_val" in m and "reset" in m for m in logs), logs)
        self.assertEqual(load_checkpoint(hold)[2]["step"], ck_before["step"] + 2)   # best file updated
        self.assertIsNotNone(old_best)
        pre2 = TMP / "pre2.pt"   # continued pretraining in a new job: --init, new LR plan, tokens carried
        r2b = train(TrainArgs(mode="pretrain", data=str(TMP / "pre"), out=str(pre2), steps=2, init=str(pre), **common),
                    status=lambda *_: None)
        self.assertEqual(r2b["step"], 2)
        self.assertGreater(r2b["tokens_seen"], load_checkpoint(pre)[2]["tokens_seen"])
        sft = TMP / "sft.pt"
        r3 = train(TrainArgs(mode="sft", data=str(TMP / "sft"), out=str(sft), steps=3, init=str(pre), **common),
                   status=lambda *_: None)
        self.assertEqual(r3["step"], 3)
        model, tok, ck = load_checkpoint(sft)
        self.assertEqual(ck["mode"], "sft")

        eng = HGAIEngineV11(sft, seed=1)        # not approved -> neural replies stay off
        self.assertFalse(eng.neural_enabled)
        tr = {}
        a = eng.reply("Gunsaw 개발자는 누구야?", trace=tr)
        self.assertIn("Orsoniks", a)
        self.assertEqual(tr["route"], "knowledge")      # reviewed card answered as written
        eng = HGAIEngineV11(sft, seed=1, neural="on", card_direct=False)
        tr = {}
        a = eng.reply("Gunsaw 개발자는 누구야?", trace=tr)
        self.assertIn("Orsoniks", a)          # untrained model must fail the checks and fall back
        self.assertTrue(tr["route"].startswith(("fallback", "neural")))
        self.assertTrue(tr.get("attempts"))   # card_direct=False: the model was asked first
        self.assertIn("계산하면 4", eng.reply("2+2"))
        a = eng.reply("아무 말이나 해봐")
        self.assertTrue(a)

        from hgai11.evaluate import approve, run_eval
        rep_dir = TMP / "rep"
        run_eval(sft, None, rep_dir, seed=1)
        with self.assertRaises(SystemExit):   # unscored rubric is refused
            approve(sft, rep_dir / "eval_report.json", rep_dir / "human_rubric.csv", by="test")
        import csv
        path = rep_dir / "human_rubric.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        for r in rows:
            r.update(naturalness_1to5="4", correctness_1to5="4", persona_1to5="4")
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        info = approve(sft, rep_dir / "eval_report.json", rep_dir / "human_rubric.csv", by="test")
        self.assertTrue(info["neural"])
        self.assertTrue(HGAIEngineV11(sft).neural_enabled)

        fp16 = TMP / "fp16.pt"
        export_fp16(sft, fp16)
        q = HGAIEngineV11(fp16, int8=True, seed=1)
        self.assertTrue(q.neural_enabled)        # approval survives export
        self.assertTrue(q.reply("안녕"))
        self.assertTrue(quantize_int8(model) is not model)


class EngineNoModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hgai11.engine import HGAIEngineV11
        cls.e = HGAIEngineV11(None)

    def setUp(self):
        self.e.history.clear()

    def test_routes(self):
        tr = {}
        self.assertIn("Orsoniks", self.e.reply("Who developed Gunsaw?", trace=tr))
        self.assertEqual((tr["route"], tr["detail"]), ("knowledge", "card-source"))
        a = self.e.reply("Gunsaw 출시 연도 알려줘", trace=tr)
        self.assertEqual(tr["route"], "abstain")
        self.assertFalse(re.search(r"\d{4}", a))
        self.assertIn("기억했다냥", self.e.reply("내 이름은 나비야"))
        self.assertIn("나비", self.e.reply("내 이름 기억해?"))

    def test_question_report_without_model(self):
        from hgai11.ask import run_questions
        summary = run_questions(None, TMP / "ask")
        self.assertGreaterEqual(summary["questions"], 45)
        self.assertEqual(summary["model_neural_replies"], 0)
        md = (TMP / "ask" / "questions.md").read_text(encoding="utf-8")
        self.assertIn("Orsoniks", md)
        self.assertIn("144", md)

    def test_followup_uses_history(self):
        self.e.reply("C:U의 OSPREY는 뭘 옮겨?")
        self.assertIn("건물 전체", self.e.reply("그 장비는 뭘 옮겨?"))


class ReviewTests(unittest.TestCase):
    def test_only_accepted_items_are_written(self):
        from hgai11.review import review
        q = TMP / "queue.jsonl"
        q.write_text("\n".join(json.dumps({"question": f"q{i}", "suggestion": f"a{i}", "reviewed": False}) for i in range(3)),
                     encoding="utf-8")
        acc = TMP / "accepted.jsonl"
        answers = iter(["a", "r", "e", "고친 답이다냥"])
        stats = review(q, acc, ask=lambda _: next(answers), show=lambda *_: None)
        self.assertEqual(stats, {"accepted": 2, "rejected": 1, "skipped": 0})
        lines = [json.loads(l) for l in acc.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[1]["messages"][-1]["content"], "고친 답이다냥")
        self.assertTrue(all(l["reviewed"] for l in lines))


if __name__ == "__main__":
    unittest.main()

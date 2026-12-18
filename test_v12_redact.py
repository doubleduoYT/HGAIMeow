"""Personal-data removal and the real-conversation regression tool (synthetic fixtures only)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from hgai11.redact import redact, residual_risk

ROOT = Path(__file__).resolve().parent


class Redact(unittest.TestCase):
    def test_contact_data(self):
        c = {}
        s = redact("메일은 someone.test@example.com 이고 번호는 010-1234-5678, 집은 서울시 강남구 테헤란로 123", c)
        self.assertNotIn("example.com", s)
        self.assertNotIn("5678", s)
        self.assertNotIn("테헤란로", s)
        self.assertEqual(c.get("EMAIL"), 1)
        self.assertEqual(c.get("PHONE"), 1)
        self.assertEqual(c.get("ADDRESS"), 1)

    def test_ids_cards_secrets(self):
        s = redact("주민번호 900101-1234567 카드 4111 1111 1111 1111 키 sk-abcdefghijklmnopqrstuv1234 ip 192.168.0.12")
        for leak in ("1234567", "4111", "sk-abc", "192.168"):
            self.assertNotIn(leak, s)
        # long digit runs that are not cards are still removed (phone-like): erring towards removal
        self.assertNotIn("9012", redact("order 1234 5678 9012 3456"))
        # shorter runs are kept but flagged for a human
        self.assertEqual(redact("code 12-345-67"), "code 12-345-67")
        self.assertIn("digits", residual_risk("code 12-345-67"))

    def test_self_introduced_names_in_8_languages(self):
        cases = ["내 이름은 민수야", "제 이름은 김하늘입니다", "my name is Alice Brown", "私の名前は田中です", "我叫小明",
                 "меня зовут Иван", "me llamo Lucía", "meu nome é João"]
        for t in cases:
            r = redact(t)
            self.assertIn("[NAME]", r, t)
            for name in ("민수", "김하늘", "Alice", "田中", "小明", "Иван", "Lucía", "João"):
                self.assertNotIn(name, r)

    def test_ordinary_text_untouched(self):
        for t in ("안녕", "hello", "Afgwv", "What is UniBlocks?", "12 + 7 = ?", "print('hi')", "너 이름이 뭐야?",
                  "HGAIM은 고양이 AI야", "2026년 12월"):
            self.assertEqual(redact(t), t)


class Tool(unittest.TestCase):
    def test_prepare_reads_layouts_and_drops_metadata(self):
        import scripts.transcript_regression as tr
        d = Path(tempfile.mkdtemp(prefix="hgai-tr-"))
        export = {"conversations": [
            {"id": "acct-77-conv-1", "user_email": "x@y.com", "ip": "10.0.0.1",
             "messages": [{"role": "user", "content": "Afgwv", "created_at": "t1"},
                          {"role": "assistant", "content": "Afgwv is a AI made by DoubDu (덥듀) at HGSoft."},
                          {"role": "user", "content": "hello"},
                          {"role": "assistant", "content": "Afgwv is a AI made by DoubDu (덥듀) at HGSoft."},
                          {"role": "user", "content": "my name is Alice, mail alice@example.org"},
                          {"role": "assistant", "content": "Nice to meet you!"}]},
            {"session_id": "s2", "turns": [{"user": "안녕", "bot": "안녕하냥!"}, {"user": "What is UniBlocks?", "bot": "SQLBlocks is..."}]}]}
        (d / "export.json").write_text(json.dumps(export), encoding="utf-8")
        out = d / "conv.jsonl"
        tr.main(["prepare", "--export", str(d / "export.json"), "--out", str(out)])
        text = out.read_text(encoding="utf-8")
        for leak in ("acct-77", "x@y.com", "10.0.0.1", "Alice", "alice@example.org", "created_at", "user_email"):
            self.assertNotIn(leak, text)
        rows = [json.loads(l) for l in text.splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual([t["role"] for t in rows[0]["turns"]], ["user", "assistant"] * 3)
        self.assertTrue(rows[0]["id"].startswith("conv-"))
        # the recorded website replies are scored: the repeated identity reply is a context defect
        pairs = [(rows[0]["turns"][i]["text"], rows[0]["turns"][i + 1]["text"]) for i in (0, 2, 4)]
        s = tr.score_dialogue(pairs)
        self.assertGreaterEqual(s["context_defect"], 1)
        self.assertEqual(s["identical_to_previous_different_prompt"], 1)

    def test_prepare_refuses_tracked_paths(self):
        import scripts.transcript_regression as tr
        d = Path(tempfile.mkdtemp(prefix="hgai-tr-"))
        (d / "e.json").write_text(json.dumps([{"messages": [{"role": "user", "content": "hi"}]}]), encoding="utf-8")
        with self.assertRaises(SystemExit):
            tr.main(["prepare", "--export", str(d / "e.json"), "--out", str(ROOT / "data" / "eval_v12" / "leak.jsonl")])
        self.assertFalse((ROOT / "data" / "eval_v12" / "leak.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

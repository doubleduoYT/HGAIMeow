"""Korean 냥체 pass (hgai11/gen/nyang_ko.py) and the sampling weights of added SFT sets."""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hgai11.gen.nyang_ko import apply, eligible_turns, ko_nyang, polite_nyang
from hgai11.persona import nyang_count
from hgai11.sft_data import ADDED_MIX, FAMILY, added_mix, family_of

ROOT = Path(__file__).resolve().parent


def row(*turns, **kw):
    return {"messages": [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)],
            "lang": "ko", "source": "rel-release", "group": "g" + str(hash(turns)), **kw}


class Endings(unittest.TestCase):
    def test_conjugation(self):
        for a, b in {"서울이야.": "서울이다냥.", "프랑스의 수도는 파리야.": "프랑스의 수도는 파리다냥.",
                     "잘 모르겠어.": "잘 모르겠다냥.", "그건 아니야.": "그건 아니다냥.", "처음 들어 봐.": "처음 들어 봐냥.",
                     "오늘 뭐 했어?": "오늘 뭐 했어냥?", "푹 쉬세요.": "푹 쉬면 좋겠다냥.", "물을 뜻합니다.": "물을 뜻한다냥.",
                     "30이야.": "30이다냥.", "꼭 해야.": "꼭 해야냥."}.items():
            self.assertEqual(ko_nyang(a), b)

    def test_never_yo_nyang(self):
        for a, b in {"태평양이에요.": "태평양이다냥.", "파이썬은 언어예요.": "파이썬은 언어다냥.", "아니에요.": "아니다냥.",
                     "운동이 필요해요.": "운동이 필요하다냥.", "매일 운동해요.": "매일 운동한다냥.", "정말 쉬워요.": "정말 쉽다냥.",
                     "버스로 가요.": "버스로 간다냥.", "책이 많아요.": "책이 많다냥.", "밥을 먹어요.": "밥을 먹는다냥.",
                     "같이 해 볼게요.": "같이 해 보겠다냥.", "네, 알겠어요.": "응, 알겠다냥.", "점심 먹었어요?": "점심 먹었어냥?",
                     "그쪽으로 가지 마세요.": "그쪽으로 가지 않으면 좋겠다냥.",
                     "저도 즐거웠어요. 좋은 하루 보내세요냥.": "나도 즐거웠어. 좋은 하루 보내면 좋겠다냥.",
                     "안녕하세요! 만나서 반가워요.": "안녕! 만나서 반갑다냥."}.items():
            self.assertEqual(ko_nyang(a), b)
        self.assertEqual(ko_nyang("정말 중요."), "정말 중요.")   # a noun, not an ending

    def test_never_formal_nyang(self):
        for a, b in {"조지 워싱턴입니다.": "조지 워싱턴이다냥.", "아프리카입니다.": "아프리카다냥.", "아닙니다.": "아니다냥.",
                     "밥을 먹습니다.": "밥을 먹는다냥.", "사람이 많습니다.": "사람이 많다냥.", "날씨가 춥습니다.": "날씨가 춥다냥.",
                     "서로 다릅니다.": "서로 다르다냥.", "매우 중요합니다.": "매우 중요하다냥.", "내용을 요약합니다.": "내용을 요약한다냥.",
                     "전기를 공급합니다.": "전기를 공급한다냥.", "마음이 급합니다.": "마음이 급하다냥.", "별이 보입니다.": "별이 보인다냥.",
                     "사용하지 않습니다.": "사용하지 않는다냥.", "중요하지 않습니다.": "중요하지 않다냥.", "같이 갑시다.": "같이 가자냥.",
                     "무엇입니까?": "무엇이냥?", "'감사합니다'라는 뜻입니다.": "'감사합니다'라는 뜻이다냥.",
                     "바다가 넓습니다. 고래가 삽니다냥.": "바다가 넓다. 고래가 산다냥."}.items():
            self.assertEqual(ko_nyang(a), b)
        for t in ("프랑스: DS\n미국: 포드, 테슬라", "망치: 유용하다\n부리토: 유용하지 않다"):
            self.assertEqual(ko_nyang(t), t)

    def test_polite_nyang(self):
        for t in ("쉬세요냥", "서울입니다냥.", "있습니다냥"):
            self.assertTrue(polite_nyang(t), t)
        for t in ("아니다냥.", "혼자가 아니다냥", "서울이다냥."):
            self.assertFalse(polite_nyang(t), t)

    def test_hybrid_never_yo_nyang(self):
        from hgai11.engine import style
        for t in ("물은 100도에서 끓어요.", "야옹! 푹 쉬세요.", "바다는 태평양이에요.", "바다는 태평양입니다."):
            self.assertFalse(polite_nyang(style(t, "ko")))
            self.assertIn("다냥", style(t, "ko"))

    def test_statement_before_question(self):
        self.assertEqual(ko_nyang("처음 봐. 더 말해 줄래?"), "처음 봐냥. 더 말해 줄래?")

    def test_left_alone(self):
        for t in ("42", "READY", "수박, 키위, 복숭아", "캐나다.", "강아지.", "한국어.", "친구야!", "먀아…",
                  "이미 고양이다냥.", "```python\nprint(1)\n```", "예제야.\n```sql\nSELECT 1;\n```", "- 하나야\n- 둘이야"):
            self.assertEqual(ko_nyang(t), t)

    def test_idempotent(self):
        t = ko_nyang("좋아! 같이 해 보자. 언제 시작할까?", second=True)
        self.assertEqual(ko_nyang(t, second=True), t)


class Boundary(unittest.TestCase):
    def test_plain_request_holds_for_the_rest_of_the_dialogue(self):
        r = row("안녕", "반가워.", "고양이 말투 말고 평범하게 말해줘", "알겠어요.", "수도가 어디야?", "서울이야.")
        self.assertEqual(list(eligible_turns(r)), [1])

    def test_exact_and_scored_answers(self):
        self.assertEqual(list(eligible_turns(row("냥 같은 말은 빼고 답해 줘. 물은 몇 도에 끓어?", "100도야."))), [])
        self.assertEqual(list(eligible_turns(row("숫자로만 답해. 40+2는?", "42야."))), [])
        self.assertEqual(list(eligible_turns(row("7+5는?", "12야.", category="arithmetic"))), [])
        self.assertEqual(list(eligible_turns(row("영어로 뭐야", "사과야.", reply_lang="en"))), [])

    def test_protected_answer_is_never_produced(self):
        r = row("몇이야?", "10이야.")
        self.assertEqual(apply([r], random.Random(0), blocked=lambda t: t == "10이다냥."), 0)
        self.assertEqual(r["messages"][1]["content"], "10이야.")

    def test_committed_sets_speak_nyang(self):
        rows = [json.loads(l) for p in ("data/sft_v12/persona_20261216.jsonl", "data/sft_rel/release_20261221.jsonl")
                for l in (ROOT / p).open(encoding="utf-8")]
        exempt = [(r, i, m["content"]) for r in rows for i, m in enumerate(r["messages"])
                  if m["role"] == "assistant" and i not in set(eligible_turns(r))]
        apply(rows, random.Random(0))
        voiced = [nyang_count(r["messages"][i]["content"]) > 0 for r in rows for i in eligible_turns(r)]
        self.assertGreater(sum(voiced) / len(voiced), 0.99)
        self.assertFalse([1 for r in rows for i in eligible_turns(r) if polite_nyang(r["messages"][i]["content"])])
        for r, i, before in exempt:
            self.assertEqual(r["messages"][i]["content"], before)


class SamplingWeights(unittest.TestCase):
    BASE = {"dialogue": 0.5, "legacy": 0.5}

    def rows(self):
        return ([{"source": "legacy"}] * 100 + [{"source": "dialogue"}] * 100 + [{"source": "v12-persona"}] * 100
                + [{"source": "rel-release"}] * 100)

    def test_added_sets_do_not_fall_into_legacy(self):
        for s in ADDED_MIX:
            self.assertEqual(family_of(s), s)
        w = added_mix(self.rows(), self.BASE)
        self.assertAlmostEqual(w["v12-persona"], ADDED_MIX["v12-persona"], places=3)
        self.assertAlmostEqual(w["dialogue"], w["legacy"], places=3)

    def test_every_generated_source_has_its_own_family(self):
        """A new set whose source is not registered would silently share the legacy weight."""
        for p in list((ROOT / "data" / "sft_v12").glob("*.jsonl")) + list((ROOT / "data" / "sft_rel").glob("*.jsonl")):
            for s in {json.loads(l)["source"] for l in p.open(encoding="utf-8")}:
                self.assertIn(s, FAMILY, p.name)

    def test_family_without_weight_is_an_error(self):
        with self.assertRaises(ValueError):
            added_mix(self.rows() + [{"source": "external-ja"}], self.BASE)

    def merge(self, *extra):
        d = Path(tempfile.mkdtemp())
        base = [row(f"질문 {i}", f"{i}번째 이야기야.", source="legacy", family="legacy") for i in range(300)]
        (d / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in base), encoding="utf-8")
        (d / "val.jsonl").write_text("", encoding="utf-8")
        (d / "mix.json").write_text(json.dumps({"legacy": 1.0}), encoding="utf-8")
        subprocess.run([sys.executable, "scripts/merge_extra_sft.py", "--sft-dir", str(d), "--add",
                        "data/sft_v12/persona_20261216.jsonl:300", *extra, "--out", str(d / "r.json")],
                       cwd=ROOT, check=True, capture_output=True)
        return ([json.loads(l) for l in (d / "train.jsonl").open(encoding="utf-8")],
                json.loads((d / "mix.json").read_text()), json.loads((d / "r.json").read_text()))

    def test_merge_rewrites_the_mix_and_the_voice(self):
        rows, mix, rep = self.merge("--ko-nyang")
        self.assertAlmostEqual(mix["v12-persona"], ADDED_MIX["v12-persona"], places=3)
        self.assertGreater(rep["ko_nyang"]["after"]["eligible_nyang"], 0.98)
        self.assertTrue(all("다냥" in r["messages"][1]["content"] for r in rows if r["source"] == "legacy"))

    def test_legacy_mix_reproduces_old_runs(self):
        rows, mix, rep = self.merge("--legacy-mix")
        self.assertEqual(mix, {"legacy": 1.0})
        self.assertNotIn("mix", rep)
        self.assertEqual({r["family"] for r in rows}, {"legacy"})


if __name__ == "__main__":
    unittest.main()

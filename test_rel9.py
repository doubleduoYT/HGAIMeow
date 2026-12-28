"""REL-9: chained SFT sessions, the REL-9 evaluation and the comparison with the deployed model."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WF = ROOT / ".github" / "workflows"


class Workflow(unittest.TestCase):
    def test_sessions_chain_and_keep_checkpoints(self):
        import yaml
        jobs = yaml.safe_load((WF / "sft_ablation_v12.yml").read_text())["jobs"]
        for k in range(1, 7):
            j = jobs[f"sft{k}"]
            self.assertEqual(j["uses"], "./.github/workflows/sft_ablation_session.yml")
            self.assertEqual(j["with"]["session"], k)
            if k > 1:
                self.assertIn(f"sft{k - 1}", j["needs"])
                self.assertIn("!cancelled()", j["if"])
        self.assertIn("sft6", jobs["sft"]["needs"])
        s = yaml.safe_load((WF / "sft_ablation_session.yml").read_text())["jobs"]["sft"]
        saves = [x for x in s["steps"] if "upload-artifact" in x.get("uses", "")]
        self.assertEqual(len(saves), 2)
        for x in saves:
            self.assertIn("work/checkpoints/hgai11_sft*.pt", x["with"]["path"])
        self.assertLess(2 * 140 + 40, s["timeout-minutes"])

    def test_nothing_releases_or_deploys(self):
        for f in ("sft_ablation_v12.yml", "sft_ablation_session.yml", "sft_rel_next.yml"):
            t = (WF / f).read_text()
            for bad in ("contents: write", "gh release", "git push", "install_experimental"):
                self.assertNotIn(bad, t, f)

    def test_variants_differ_only_in_the_voice(self):
        c = json.loads((ROOT / "reports/release/rel9/SFT_REL9.json").read_text(encoding="utf-8"))
        a, b = c["variants"]["RSAEVM"]["merge"], c["variants"]["RSAEVN"]["merge"]
        self.assertEqual(b, a + ["--ko-nyang"])
        self.assertEqual((c["sft_steps"], c["cpu_amp"]), (12000, "off"))
        self.assertEqual(c["baseline"]["sha256"], json.loads((ROOT / "reports/v11/experimental/50751981313-RSA-owner-authorization.json").read_text())["int8_npz_sha256"])

    def test_newest_checkpoint_is_chosen(self):
        """fetch_sft_checkpoint.sh with a stub gh: s10a > s2b > s2a, and an unusable one is skipped."""
        d = Path(tempfile.mkdtemp())
        (d / "gh").write_text("""#!/bin/bash
if [ "$1" = api ]; then case "$2" in *page=1) printf '%s\\n' ablation-V-s2a-unapproved ablation-V-s10a-unapproved ablation-V-s2b-unapproved ablation-VN-s11a-unapproved ablation-V-s1b-unapproved;; esac; exit 0; fi
while [ $# -gt 0 ]; do case "$1" in -n) N=$2;; -D) D=$2;; esac; shift; done
mkdir -p "$D/checkpoints" "$D/reports"
[ "$N" = ablation-V-s10a-unapproved ] && exit 0
echo x > "$D/checkpoints/hgai11_sft.last.pt"; echo '{}' > "$D/reports/sft_log.jsonl"
""")
        (d / "gh").chmod(0o755)
        env = {"PATH": f"{d}:/usr/bin:/bin", "GITHUB_REPOSITORY": "x/y"}
        r = subprocess.run([str(ROOT / "scripts/fetch_sft_checkpoint.sh"), "1", "V", str(d / "out")], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("artifact ablation-V-s2b-unapproved", r.stdout)
        r = subprocess.run([str(ROOT / "scripts/fetch_sft_checkpoint.sh"), "1", "OTHER", str(d / "o2")], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.set = [json.loads(l) for l in (ROOT / "data/eval_release/rel9_v1.jsonl").open(encoding="utf-8")]

    def judge(self, kind, reply, lang="ko", **match):
        from scripts.eval_rel9 import judge
        sc = next(s for s in self.set if s["kind"] == kind and s["lang"] == lang and all(s.get(k) == v for k, v in match.items()))
        return judge(sc, reply)

    def test_identity_answers_of_the_project_are_right_and_not_confused(self):
        from hgai11.identity import ANSWERS
        for lang, a in ANSWERS["service"].items():
            for t in a:
                j = self.judge("identity", t, lang, relation="model_vs_service")
                self.assertTrue(j["correct"] and not j["confused"], (lang, t))
        for key in ("who_are_you", "who_made_you", "org"):
            for lang, a in ANSWERS[key].items():
                for t in a:
                    self.assertFalse(self.judge("identity", t, lang, relation="org_kind")["confused"], (lang, t))

    def test_confusions(self):
        for lang, t in (("en", "HGSoft is the name of a person, meow."), ("ko", "덥듀는 회사 이름이야."), ("ko", "HGSoft는 덥듀가 만든 고양이 AI야."),
                        ("ko", "HGAIM은 HGSoft의 AI 서비스로, 덥듀가 만들었어."), ("zh-Hans", "HGSoft是HGSoft的DoubDu开发的猫咪AI。")):
            self.assertTrue(self.judge("identity", t, lang, relation="org_kind")["confused"], t)

    def test_nonsense_with_nyang_is_not_natural(self):
        for t in ("議員  исправ은 1982년 6월 25일에 1993년이다냥.", "냥? ", "푹 쉬세요냥.", "좋아이야냥."):
            self.assertFalse(self.judge("voice", t)["natural"], t)
        self.assertTrue(self.judge("voice", "오늘 정말 고생 많았다냥. 따뜻한 물로 씻고 푹 쉬어.")["natural"])

    def test_cat_style_fails_where_it_is_not_wanted(self):
        self.assertFalse(self.judge("calc", "42다냥.")["ok"])
        self.assertTrue(self.judge("calc", "42야.")["ok"])

    def test_worse_or_unmeasured_is_never_ok(self):
        from scripts.compare_deployed import compare
        self.assertEqual(compare({"loop_rate": 0.1}, {"loop_rate": 0.0})["worse"], ["loop_rate"])
        self.assertEqual(compare({"ko_nyang_rate": 0.9}, {"ko_nyang_rate": 0.4})["better"], ["ko_nyang_rate"])
        d = Path(tempfile.mkdtemp())
        for n in ("ref-deployed", "V-last"):
            for m in ("raw", "hybrid"):
                (d / f"ablation-eval-{n}-{m}").mkdir()
        subprocess.run([sys.executable, "scripts/compare_deployed.py", str(d), "--out", str(d / "c.json")], cwd=ROOT, check=True, capture_output=True)
        c = json.loads((d / "c.json").read_text())
        self.assertFalse(c["verdict"]["V-last"]["not_worse_than_deployed"])
        self.assertFalse(c["auto_deploy"])


if __name__ == "__main__":
    unittest.main()

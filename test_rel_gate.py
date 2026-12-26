"""Release gate (scripts/release_gate.py): strict scores, missing inputs are not passes."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def summary(strict, lang_ok=1.0, cat_voice=1.0, plain_ok=1.0):
    agg = {"n": 10, "strict": strict, "n_strict_scored": 10, "lang_ok": lang_ok, "empty": 0}
    return {"all": agg, "by_set": {"heldout_inputs": agg}, "by_lang": {},
            "by_kind": {"greeting": agg, "arith": agg},
            "by_input_category": {"greeting": agg, "arithmetic": agg, "gibberish": agg, "unknown_word": agg},
            "input_defects": {"n": 10, "severe_repetition": 0},
            "persona": {"heldout_persona": {"strict": strict, "identity_ok": 1.0, "cat_voice_kept": cat_voice,
                                            "none_compliance": plain_ok}, "markers_on_exact_tasks": 0.0}}


class Gate(unittest.TestCase):
    def test_all_measured_and_good_is_eligible_missing_is_not(self):
        from release_gate import judge, measure
        ev = {"raw": summary(1.0), "hybrid": summary(1.0)}
        m = measure(ev, [], 0.99, {"leaks": 0}, {"criteria": {"accuracy": 4.5, "tone": 4.0}})
        self.assertTrue(judge(m)["release_eligible"])
        m = measure(ev, [], 0.99, {"leaks": 0}, None)  # no independent review
        j = judge(m)
        self.assertFalse(j["release_eligible"])
        self.assertIn("not_measured", {r["status"] for r in j["criteria"]})

    def test_low_strict_fails(self):
        from release_gate import judge, measure
        m = measure({"raw": summary(0.5), "hybrid": summary(1.0)}, [], 0.99, {"leaks": 0}, {"criteria": {"a": 5}})
        bad = {r["criterion"] for r in judge(m)["criteria"] if r["status"] == "fail"}
        self.assertIn("raw_core_strict", bad)
        self.assertIn("persona_daily_strict", bad)

    def test_voice_must_be_kept_where_it_belongs_and_dropped_where_it_does_not(self):
        """The deployed RSA model's own replies: the voice on 0.336 of the warm items and cat
        style on 0.417 of the plain requests. Both directions are criteria, so a model that
        wears the personality only when the Hybrid styler adds it is not release-eligible."""
        from release_gate import judge, measure
        m = measure({"raw": summary(1.0, cat_voice=0.336, plain_ok=0.583), "hybrid": summary(1.0)},
                    [], 0.99, {"leaks": 0}, {"criteria": {"a": 5}})
        bad = {r["criterion"] for r in judge(m)["criteria"] if r["status"] == "fail"}
        self.assertEqual({"raw_cat_voice_kept", "plain_request_no_cat_style"}, bad)

    def test_cli_runs_on_a_report(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.json"
            p.write_text(json.dumps({"modes": {"raw": {"summary": summary(0.2)}}}))
            r = subprocess.run([sys.executable, str(ROOT / "scripts/release_gate.py"), "--eval", str(p), "--out",
                                str(Path(d) / "g.json")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("release_eligible: False", r.stdout)


if __name__ == "__main__":
    unittest.main()

import hashlib
import tempfile
import unittest
from pathlib import Path
from hgai11.ai_review_evidence import validate, LANGS

class EvidenceTest(unittest.TestCase):
    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"candidate.npz"
            p.write_bytes(b"test")
            c = "a"*40
            e = dict(reviewer_type="ai", reviewer="ChatGPT", forced=False, source_commit=c,
                     artifact_sha256=hashlib.sha256(b"test").hexdigest(), params=26450304,
                     vocab_size=32000, raw_empty=0, raw_accuracy=.8, int8_top1=.95,
                     language_match={l:.95 for l in LANGS},
                     independent_samples=[dict(lang=l,prompt=str(i),fp32_reply="a",int8_reply="a",rationale="test",naturalness=4,correctness=4,persona=4) for l in LANGS for i in range(6)])
            for k in ("training_complete","automated_checks_passed","ko_en_no_regression","fp32_int8_generation_compared","security_tests_passed","service_tests_passed"):
                e[k]=True
            self.assertTrue(validate(e,p,c)["evidence_valid"])
            self.assertFalse(validate(e,p,c)["deploy_allowed"])
            for k,v in (("raw_accuracy",.79),("forced",True),("artifact_sha256","0"*64),("int8_top1",float("nan")),("reviewer_type","human")):
                self.assertFalse(validate(dict(e,**{k:v}),p,c)["evidence_valid"])
            self.assertFalse(validate({},p,c)["evidence_valid"])

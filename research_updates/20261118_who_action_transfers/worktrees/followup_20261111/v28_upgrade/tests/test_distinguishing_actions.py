from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import distinguishing_actions as r


class DistinguishingActionsTests(unittest.TestCase):
    def test_length_and_frequency_do_not_establish_a_source_difference(self):
        fields=["delta comet comet","delta comet", "unrelated stone"]
        cert=r.certify(fields,[2,8,9],0,"delta comet")
        self.assertFalse(cert["passed"])
        self.assertIsNone(cert["rivals"][0]["distinguishing"])
        self.assertIsNotNone(cert["rivals"][1]["distinguishing"])

    def test_each_rival_needs_a_visible_distinguishing_term(self):
        texts=["violet orbit navy", "violet sample", "navy orbit"]
        cert=r.certify(texts,[0,2,4],0,"navy orbit violet")
        self.assertTrue(cert["passed"])
        for rival in cert["rivals"]:
            w=rival["distinguishing"]
            a,b=w["field_span"]
            q,t=w["query_span"]
            self.assertEqual(texts[0][a:b],"navy orbit violet"[q:t])
            self.assertEqual(r.digest(texts[0][a:b]),w["field_quote_sha256"])

    def test_comparison_searches_the_entire_uncropped_rival(self):
        rival=("stone "*500)+" violet navy "+("stone "*500)
        cert=r.certify(["violet navy",rival,"pine meadow"],[3,5,7],0,"violet navy")
        self.assertFalse(cert["passed"])
        self.assertIsNone(cert["rivals"][0]["distinguishing"])


if __name__=="__main__":
    unittest.main()

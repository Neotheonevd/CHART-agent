from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import transfer_stability as s


class StabilityTests(unittest.TestCase):
    def test_one_decisive_word_and_repeated_tokens(self):
        idx=s.retrieval.Index(["alpha delta berry","river forest","pearl stone"])
        query="alpha alpha delta"
        self.assertEqual(idx.rank(query)["index"],0)
        proof=s.term_stability(idx,query,0)
        self.assertEqual(proof["tested"],2)
        self.assertFalse(proof["stable"])
        self.assertEqual(len(proof["failures"]),2)
        self.assertTrue(s.term_stability(idx,query+" berry",0)["stable"])

    def test_independent_sides_have_explicit_ablations(self):
        who={"own":{"step":7}}
        checked={"own":{"stable":True},"other":{"stable":False}}
        self.assertIsNone(s.choose("both_stable",who,checked))
        self.assertEqual(s.choose("own_stable",who,checked),who["own"])
        self.assertIsNone(s.choose("response_stable",who,checked))
        self.assertEqual(s.choose("agreement",who,checked),who["own"])


if __name__=="__main__":
    unittest.main()

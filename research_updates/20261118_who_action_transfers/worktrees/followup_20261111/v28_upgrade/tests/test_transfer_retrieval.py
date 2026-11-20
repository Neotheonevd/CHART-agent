from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import transfer_retrieval as r


class TransferRetrievalTests(unittest.TestCase):
    def test_ties_and_ubiquitous_terms_abstain(self):
        idx=r.Index(["visit Alpha comet", "visit Delta comet"])
        self.assertIsNone(idx.rank("visit comet"))
        self.assertIsNone(idx.rank("Alpha"))
        self.assertIsNone(idx.rank("Alpha Delta"))
        self.assertEqual(r.Index(["batch 323","batch 611"]).rank("batch 611")["index"],1)

    def test_large_trace_cannot_outvote_two_other_cases(self):
        def obs(hit):
            return dict(family="delegation_recipient",side="own",bin="high",hit=hit)
        learned=r.learn([("a",[obs(True)]*40),("b",[obs(False)]),("c",[obs(False)])])
        self.assertFalse(learned["delegation_recipient/own/high"]["admitted"])
        learned=r.learn([("a",[obs(True)]*40),("b",[obs(True)]),("c",[obs(False)])])
        self.assertTrue(learned["delegation_recipient/own/high"]["admitted"])
        self.assertFalse(r.learn([("a",[obs(True)]*40)])["delegation_recipient/own/high"]["admitted"])

    def test_cross_channel_agreement_and_unsupported_experience(self):
        own=dict(step=3,bin="high")
        alternatives=dict(own=own,other=dict(step=7,bin="high"))
        self.assertIsNone(r.select("fixed_agreement","sample",alternatives,None))
        alternatives["other"]["step"]=3
        self.assertEqual(r.select("fixed_agreement","sample",alternatives,None),own)
        self.assertIsNone(r.select("calibrated","sample",alternatives,{}))
        self.assertEqual(r.select("owned_only","sample",alternatives,{"sample/own/high":{"admitted":True}}),own)


if __name__=="__main__":
    unittest.main()

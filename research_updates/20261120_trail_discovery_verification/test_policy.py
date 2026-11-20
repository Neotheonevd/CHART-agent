import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy


class SourceEdits(unittest.TestCase):
    def setUp(self):
        self.draft = {"D0": ["a", "wrong"], "D1": ["b", "other"]}
        self.offers = {"C0": ["a", "right"], "C1": ["c", "other"]}
        self.v = dict(offer="C0", action="replace", kind="direct", old="D0", at=[0, 4, 8, "h"],
                      before=[0, 60, 7, "h2"], effect=None, related=True)

    def test_confirmed_replace_and_unresolved_old(self):
        pairs, edits = policy.edits(self.draft, self.offers, [self.v])
        self.assertEqual(pairs, [["a","right"],["b","other"]])
        self.assertEqual(edits[0]["removed"], "D0")
        pairs, edits = policy.edits(self.draft, self.offers, [dict(self.v, before=None)])
        self.assertEqual(pairs, [["a","right"],["a","wrong"],["b","other"]])
        self.assertIsNone(edits[0]["removed"])

    def test_actual_use_needs_distinct_citations(self):
        action = dict(self.v, kind="used", effect=[0, 8, 5, "overlap"])
        self.assertFalse(policy.edits(self.draft, self.offers, [action])[1])
        self.assertTrue(policy.edits(self.draft, self.offers, [dict(action, effect=[0,12,5,"beside"])])[1])
        self.assertFalse(policy.edits(self.draft, self.offers, [dict(self.v, at=None)])[1])

    def test_malformed_nominations_and_duplicate_ids(self):
        tr = SimpleNamespace(events=[{"identifier":"a"},{"identifier":"b"}])
        suggestions = [{"event":True,"category":"right"},{"event":0,"category":"right"},
                       {"event":0,"category":"right"},{"event":5,"category":"wrong"}]
        self.assertEqual(policy.ordered_pairs({"findings":suggestions}, tr, ["right","wrong"]), [["a","right"]])
        raw = [{"offer":"C0","action":"replace","old":"D0","kind":"direct"},
               {"offer":"C0","action":"add","kind":"used"},{"offer":["C1"]}]
        rows = policy.read_verdicts({"verdicts":raw}, self.offers, self.draft,
                                    {"a":0,"b":1,"c":2}, lambda event, quote: None)
        self.assertEqual(len(rows), 1)
        self.assertFalse(policy.edits(self.draft, self.offers, rows)[1])

    def test_anonymized_pool_and_label_free_signal(self):
        floor = [["b","other"]]
        fresh = [["a","right"],["b","other"],["c","other"]]
        peer = [["a","right"],["b","wrong"]]
        offers = policy.make_pool(floor, fresh, peer, {"a":0,"b":1,"c":2}, ["right","wrong","other"], "draw")
        self.assertEqual(len(offers), 3)
        picked = next(k for k,v in offers.items() if v==["c","other"])
        self.assertEqual(policy.evidence_utility(fresh, peer, floor, offers, [{"offer":picked}]),4)
        self.assertEqual(policy.evidence_utility(fresh, peer, floor, offers, []),-1)


if __name__ == "__main__":
    unittest.main()

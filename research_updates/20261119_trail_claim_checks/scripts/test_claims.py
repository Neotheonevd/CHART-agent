"""Focused checks for role, timing and independent withdrawal in the final reader."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims


class ClaimTest(unittest.TestCase):
    def setUp(self):
        self.texts = ["Sent booking ABC-735 to the updater.", "Sent booking ABC-735 to the updater.",
                      "Ticket ABC-735 successfully updated."]
        self.events = [dict(span_id=str(i), name="node", content=s) for i, s in enumerate(self.texts)]
        self.desc = {
            "atoms": [[i, 0, len(s)] for i,s in enumerate(self.texts)],
            "nodes": [[None,[["model_output",[0]]]],[0,[["arguments_received_by_tool",[1]]]],[1,[["tool_return",[2]]]]],
            "draft": [[1,0]], "leads": [], "endpoints": [], "kinds": ["LLM","TOOL","TOOL"],
        }
        self.intervals = [[0,len(self.texts[1])]]
        self.tax = {"categories":["Tool Selection Errors","Goal Deviation"],"definitions":{}}
        self.raw = {"challenges":[dict(draft_id=0,at=1,witness=0,basis="misattributed",finding="faithful_relay")],
                    "additions":[], "joint":[]}

    def test_positive_relay_does_not_require_new_charge(self):
        legacy = claims.decide(self.desc,self.intervals,self.events,self.tax,self.raw,"anchor")
        proposed = claims.decide(self.desc,self.intervals,self.events,self.tax,self.raw,"both")
        self.assertEqual(legacy[0],[("1","Tool Selection Errors")])
        self.assertEqual(proposed[0],[])
        self.assertEqual(proposed[1][0]["finding"],"faithful_relay")

    def test_unrelated_observation_cannot_withdraw_old_charge(self):
        events = deepcopy(self.events)
        events[0]["content"] = "Z" * len(self.texts[0])
        self.assertEqual(claims.decide(self.desc,self.intervals,events,self.tax,self.raw,"both")[0],
                         [("1","Tool Selection Errors")])

    def test_new_charge_without_nomination_requires_its_own_observed_effect(self):
        raw={"challenges":[],"additions":[dict(at=0,category="Goal Deviation",witness=2,basis="introduces",finding="observed_effect")],"joint":[]}
        self.assertIn(("0","Goal Deviation"), claims.decide(self.desc,self.intervals,self.events,self.tax,raw,"both")[0])
        raw["additions"][0].pop("finding")
        self.assertNotIn(("0","Goal Deviation"), claims.decide(self.desc,self.intervals,self.events,self.tax,raw,"both")[0])

    def test_four_factorial_arms_show_exactly_the_same_user_material(self):
        users = [claims.build(self.desc,self.intervals,self.events,self.tax,m)[0]["messages"][1]["content"] for m in claims.MODES]
        self.assertEqual(len(set(users)),1)
        compact = claims.public_answer({**self.raw,"untrusted_extra":"discard"},self.tax["categories"])
        self.assertEqual(claims.public_answer(compact,self.tax["categories"]),compact)


if __name__ == "__main__":
    unittest.main()

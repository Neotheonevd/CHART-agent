from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import independent_nomination as n


class IndependentNominationTest(unittest.TestCase):
    def test_registration_needs_the_recorded_actor_and_a_valid_step(self):
        cards = {2: {"recorded_speaker": "Reviewer"}}
        for step, name in [("1","Reviewer"),("2","Reader"),("-1","Reviewer"),(True,"Reviewer")]:
            self.assertIsNone(n.register({"predicted_agent":name,"predicted_step":step},cards))
        self.assertEqual(n.register({"predicted_agent":"Reviewer","predicted_step":"2"},cards),
                         {"agent":"Reviewer","step":2})

    def test_location_comes_from_the_registered_event(self):
        event = "The model instead opened regional_prices.csv with default settings."
        reason = 'It opened `regional_prices.csv` without checking the currency.'
        found = n.witness(event,reason)
        self.assertEqual(event[found["start"]:found["end"]],"regional_prices.csv")
        self.assertIsNone(n.witness("Entirely different action.",reason))

    def test_phrase_is_a_contiguous_source_span_and_headers_are_excluded(self):
        text = "Agent Name: Some_Agent\nStep Number: 4\nReason for Mistake: Used a Black Walnut Flooring Sample."
        reason = n.rationale(text)
        self.assertNotIn("Agent Name",reason)
        event = "We chose a black walnut flooring sample today."
        found = n.witness(event,reason)
        self.assertTrue(found and event[found["start"]:found["end"]].strip())
        self.assertIsNone(n.witness("from the final answer","based on the final answer"))

    def test_third_candidate_requires_its_own_corroboration(self):
        seed,proposal,new = ({"agent":"A","step":i} for i in (0,2,5))
        self.assertEqual(n.selection("full",seed,new,proposal,None,True,False),"retain")
        self.assertEqual(n.selection("full",seed,new,proposal,new,True,False),"primary_witness")
        self.assertEqual(n.selection("without_new_candidate",seed,new,proposal,new,True,False),"retain")
        self.assertEqual(n.selection("full",seed,new,proposal,proposal,False,True),"retain")

    def test_removals_change_only_the_requested_condition(self):
        a,b,c=({"agent":"A","step":i} for i in range(3))
        self.assertEqual(n.selection("full",a,b,b,None,False,True),"support_witness")
        self.assertEqual(n.selection("full",a,b,b,None,False,False),"retain")
        self.assertEqual(n.selection("without_action_evidence",a,b,b,None,False,False),"registered_event")
        self.assertEqual(n.selection("without_corroboration",a,c,b,None,True,False),"primary_witness")
        self.assertEqual(n.selection("without_corroboration",a,c,b,None,False,True),"retain")
        for arm in n.ARMS:
            self.assertEqual(n.selection(arm,a,a,b,a,True,True),"retain")


if __name__ == "__main__":
    unittest.main()

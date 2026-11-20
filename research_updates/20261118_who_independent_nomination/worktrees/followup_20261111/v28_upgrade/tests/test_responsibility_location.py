import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import responsibility_location as r


class ResponsibilityLocationTest(unittest.TestCase):
    def setUp(self):
        self.history=[dict(speaker="Analyst",content="Viewed licenses and warranty card."),
                      dict(speaker="Operator",content="Prepared a northern lights forecast."),
                      dict(speaker="Analyst",content="Loaded regional_prices.csv. Replaced the municipal valuation schedule with an auction listing.")]
        self.reason="The Analyst loaded `regional_prices.csv` and replaced the municipal valuation schedule with an auction listing."

    def test_actor_filtered_source_and_exact_offsets(self):
        found=r.locate(self.history,0,"Analyst",self.reason)
        self.assertEqual((found["candidate"],found["signature"]),(2,"agreement"))
        span=found["profile"]["span"]
        self.assertEqual(self.history[2]["content"][span["start"]:span["end"]],"regional_prices.csv")
        self.assertTrue(r.choose("full",found,0,True,False,r.initial(),False))
        self.assertFalse(r.choose("mismatch_only",found,0,True,False,r.initial(),False))

    def test_cross_speaker_correction_competes_with_named_speaker(self):
        found=r.locate(self.history,1,"Analyst","The original message prepared a northern lights forecast.")
        self.assertEqual(found["candidate"],1)
        self.assertTrue(r.choose("full",found,1,False,False,r.initial(),False))

    def test_repeated_quotes_and_explicit_step_numbers_do_not_break_ties(self):
        cloned=[dict(speaker="Analyst",content=self.history[2]["content"]) for _ in range(2)]
        found=r.locate(cloned,0,"Analyst",self.reason+" Step 1.")
        self.assertIsNone(found["candidate"])
        self.assertNotIn("91",r.lead("In step 91 they opened the file."))

    def test_feedback_only_changes_enabled_policy_after_calibration(self):
        found=dict(candidate=2,signature="exact_only",original_strong=0,profile=dict(strong=1,count=1))
        state=r.initial()
        for _ in range(2):
            r.observe(state,found,0,2)
        self.assertTrue(r.choose("full",found,0,True,False,state,True))
        self.assertFalse(r.choose("full",found,0,True,False,state,False))
        self.assertFalse(r.choose("without_component_experience",found,0,True,False,state,True))
        self.assertTrue(r.choose("single_signal_allowed",found,0,True,False,state,True))
        found["original_strong"]=1
        self.assertFalse(r.choose("full",found,0,True,False,state,True))

    def test_missing_named_actor_is_retained(self):
        found=r.locate(self.history,0,"Stranger",self.reason)
        self.assertIsNone(found["candidate"])


if __name__=="__main__":
    unittest.main()

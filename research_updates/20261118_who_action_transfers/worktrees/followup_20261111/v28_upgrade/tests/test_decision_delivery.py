from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import decision_delivery as r
from test_observed_requirements import run_history


class CopyAttributionTests(unittest.TestCase):
    def test_the_same_payload_supports_two_distinct_phases(self):
        h=run_history("Find the city catalog 2006.","city catalog 2006")
        e=r.navigation.attempts(h)[0]
        current=dict(agent="Orchestrator",step=0)
        offer=r.navigation.candidate(h,e,"planner",1,0,4,"ranked_feedback")
        for reason,permitted in (("The Orchestrator accepted the wrong data.",False),
                                 ("The Orchestrator instructed the worker to search there.",True),
                                 ("The result was incomplete.",False)):
            value,proof=r.choose(h,{"reason":reason},current,offer,"phase_aware")
            self.assertEqual(value is not None,permitted)
            self.assertEqual(proof["source"],0)
        value,_=r.choose(h,{"reason":"It accepted the data."},current,offer,"no_copy_test")
        self.assertEqual(value,offer)

    def test_another_episode_or_an_actual_scope_change_remains_eligible(self):
        h=run_history("Find the city catalog 2006.","city catalog 2013")
        e=r.navigation.attempts(h)[0]
        offer=r.navigation.candidate(h,e,"planner",1,0,4,"ranked_feedback")
        self.assertIsNone(r.same_instruction(h,dict(agent="Orchestrator",step=3),offer))
        self.assertIsNone(r.same_instruction(h,dict(agent="Orchestrator",step=0),{**offer,"kind":"scope_change"}))


if __name__=="__main__":
    unittest.main()

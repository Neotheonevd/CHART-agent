import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draft_rsi import review_substitution as s


class ReviewSubstitutionTest(unittest.TestCase):
    def test_positive_receipt_is_not_always_locked(self):
        receipt={"direction":"alternative","handoff":{"status":"reselected"}}
        self.assertEqual(s.facts_boundary("facts",receipt),"open_facts")
        receipt["handoff"]["status"]="preserved"
        self.assertEqual(s.facts_boundary("facts",receipt),"preserved_input")
        self.assertEqual(s.facts_boundary("direct",receipt),"direct_review")

    def test_only_structural_gates_affect_primary_policy(self):
        for kind in (*s.LOCKED,"no_candidate"):
            self.assertTrue(s.substitute("full",kind,True))
            self.assertFalse(s.substitute("full",kind,False))
            self.assertFalse(s.substitute("reference",kind,True))
        for kind in ("open_facts","direct_review"):
            self.assertFalse(s.substitute("full",kind,True))
            self.assertTrue(s.substitute("without_guard",kind,True))
        self.assertFalse(s.substitute("without_guard","completed_invalid",True))

    def test_removal_of_new_candidates_and_second_witness(self):
        seed,prior,new=(dict(agent="A",step=i) for i in range(3))
        self.assertTrue(s.choose("full",new,seed,prior,"reader_action",True))
        self.assertFalse(s.choose("without_new_candidate",new,seed,prior,"reader_action",True))
        self.assertFalse(s.choose("full",new,seed,prior,None,True))
        self.assertTrue(s.choose("without_corroboration",new,seed,prior,None,True))
        self.assertFalse(s.choose("without_corroboration",new,seed,prior,None,False))
        self.assertFalse(s.choose("full",seed,seed,prior,"proposal",True))


if __name__=="__main__":
    unittest.main()

import unittest

import contracts
from selective_worktree_rules import who_proposal_roles as policy


class ThirdCoordinate(unittest.TestCase):
    def test_ambiguous_ranges_and_passive_relays_do_not_assign_blame(self):
        p=policy.passages("Step 3/4 wrongly selected a file; step 9 merely relayed the wrong number.")
        self.assertEqual(set(p),{3,4,9})
        self.assertFalse(any(flag for entries in p.values() for _,flag in entries))

    def test_typed_roles_and_new_authenticated_step(self):
        self.assertEqual(policy.raw_roles({"pivot":True,"consumer_step":2}),{"consumer_step":2})
        history=[{"name":actor,"content":body} for actor,body in (
            ("A","The inventory report contains multiple available batches."),
            ("B","The delivery was routed through the ordinary parcel system."),
            ("C","I selected outstanding shipment RB204 without checking the invoice."),
            ("D","I reviewed the delivery date from the account statement."))]
        cards={i:{"recorded_speaker":r["name"]} for i,r in enumerate(history)}
        trace=policy.text.Trace(dict(question="Which package?",reference_task_answer="A6",history=history),cards)
        seed=dict(step=0,agent="A",reason="Step 2 selected outstanding shipment RB204 without checking the invoice.")
        new=dict(alternative_step=1,pivot=2,consumer_step=2,hypothesis="Step 2 wrongly selected outstanding shipment RB204.")
        base={"step":3,"agent":"D"}
        targets=policy.build(trace,seed,new,base)
        choice=policy.choose("dual_diagnosis",targets,trace,base,seed)
        self.assertEqual(choice["decision"],{"agent":"C","step":2})
        self.assertEqual(choice["cite"]["step"],2)
        seed["reason"]="The delivery stopped at the end of the workday."
        targets=policy.build(trace,seed,new,base)
        self.assertIsNone(policy.choose("dual_diagnosis",targets,trace,base,seed))
        self.assertIsNotNone(policy.choose("one_diagnosis",targets,trace,base,seed))

    def test_ambiguous_equal_rank_leaves_incumbent_untouched(self):
        base=dict(step=0,agent="A")
        def one(i):
            return dict(decision=dict(step=i,agent="B"),cite={"step":i},in_probe=True,in_seed=True,roles=[],
                        strength=1,grounded=True,seed_positive=True,probe_positive=True)
        self.assertIsNone(policy.choose("dual_diagnosis",[one(1),one(2)],None,base,base))


if __name__=="__main__":
    unittest.main()

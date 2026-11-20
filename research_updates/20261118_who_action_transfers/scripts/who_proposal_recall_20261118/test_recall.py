"""Text-address, temporal-order, admission, and planner regressions."""
from dataclasses import replace
import unittest

from proposal_entry import Plan, evidence as ev, select


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.history=[{"content":s} for s in ("Initial task.","Load cube-317.csv into inventory.",
                    "The totals were wrong because cube-317.csv was incomplete.","Publish a corrected summary.")]
        self.seed={"step":3,"reason":"The report used cube-317.csv."}
        self.packet=dict(task="Find the count.",reference_task_answer="seven",original_events=[],terminal_observations={})
        self.expanded={"additional_original_windows":[dict(step=1,offset=0,text=self.history[1]["content"])]}

    def marks(self):
        return ev.locate(self.history,self.seed,self.packet,self.expanded)

    def test_observer_cannot_supply_its_own_origin(self):
        records=self.marks()
        m,=records
        self.assertEqual((m.step,m.kind,m.observer),(1,"correction",2))
        self.assertEqual(m.sha256,ev.fingerprint(self.history[1]["content"][m.start:m.end]))
        self.assertEqual(m.observation_sha256,ev.fingerprint(self.history[2]["content"][m.observation_start:m.observation_end]))
        self.history[0]["content"]="Also load cube-317.csv."
        self.assertEqual(self.marks(),[])

    def test_evidence_already_available_or_in_task(self):
        self.packet["original_events"]=[dict(step=1,excerpts=[dict(text=self.history[1]["content"])])]
        self.assertEqual(self.marks(),[])
        self.packet["original_events"]=[]
        self.packet["task"]="Check cube-317.csv."
        self.assertEqual(self.marks(),[])

    def test_source_must_precede_the_objection(self):
        self.history[0]["content"]=self.history[2]["content"]
        self.history[2]["content"]="Done."
        self.assertEqual(self.marks(),[])

    def test_unique_claim_and_local_registration(self):
        marks=self.marks()
        receipt=dict(direction="alternative",relation="changed_input",producer="p",producer_quote="cube-317.csv")
        sources={"p":dict(step=1,text=self.history[1]["content"])}
        self.assertEqual(ev.registerable(marks,1,receipt,sources,self.history),marks[0])
        for change in (dict(producer_quote="inventory"),dict(handoff={"status":"preserved"}),dict(direction="incumbent")):
            self.assertIsNone(ev.registerable(marks,1,{**receipt,**change},sources,self.history))
        self.history[2]["content"]="The total was wrong."
        claim,=self.marks()
        self.assertEqual((claim.step,claim.kind,claim.observer),(1,"claim",None))
        self.assertIsNone(ev.registerable([claim],1,receipt,sources,self.history))

    def test_plan_uses_differential_nominations(self):
        sample=dict(group="claim",expanded=1,compact=2,supported=[2])
        state=ev.learn([sample,sample,{**sample,"compact":1},{**sample,"expanded":None,"budget_stop":"expanded"}])
        self.assertEqual((state["claim"]["compact"],state["claim"]["expanded"]),(2,0))
        plan=Plan({}, {},tuple(self.marks()),True,"claim")
        self.assertEqual(select(plan,"learned",True,state),"compact")
        self.assertEqual(select(plan,"source_guided",True,state),"expanded")
        self.assertEqual(select(plan,"without_reopening",True,state),"default")
        self.assertEqual(select(replace(plan,marks=(),group="none"),"source_guided",False,None),"default")
        self.assertEqual(select(replace(plan,marks=(),group="none"),"unconditional_windows",False,None),"expanded")


if __name__=="__main__":
    unittest.main()

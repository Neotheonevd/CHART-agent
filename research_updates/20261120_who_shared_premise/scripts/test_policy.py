import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import policy as p


class PolicyTest(unittest.TestCase):
    def test_source_allowance_and_original_coordinates(self):
        for n in (1,2,29,100,2501,5400,13009):
            text=("abcdefg0123"*n)[:n]
            chunks=[text[:n//4],"",text[n//4:n//2],text[n//2:]]
            trace=p.Trace(list(zip("ABCD",chunks)),"test")
            for i,j in ((0,0),(3,3),(1,3),(3,0)):
                pieces,record=trace.open_sources({"targets":[dict(step=k,needle="abc") for k in (i,j)]})
                ranges=record["ranges"]
                self.assertTrue(all(x[1]<=y[0] for x,y in zip(ranges,ranges[1:])))
                for slice_ in pieces["focus"]+pieces["endpoint"]:
                    step,start,segment=slice_["step"],slice_["start"],slice_["text"]
                    self.assertEqual(chunks[step][start:start+len(segment)],segment)
                expected=min(p.TERMINAL_LIMIT,n//4)
                self.assertEqual((record["focus_chars"],record["endpoint_chars"]),
                                 (2*min(p.SOURCE_LIMIT,(n-expected)//2),expected))

    def test_revision_and_rollback(self):
        trace=p.Trace([("Planner","approved BLUE value"),("Worker","changed to RED value"),
                       ("Judge","rejected RED value")],"test")
        seed={k:dict(decision=dict(agent="Planner",step=0)) for k in ("corex","atap")}
        pieces={"focus":[dict(step=i,start=0,text=s) for i,s in enumerate(trace.texts[:2])],
                "endpoint":[dict(step=2,start=0,text=trace.texts[2])]}
        test=dict(targets=[dict(step=0),dict(step=1)])
        val=dict(status="revise",step=1,check=dict(step=0,quote="approved BLUE"),
                 cause=dict(step=1,quote="changed to RED"), outcome=dict(step=2,quote="rejected RED"))
        obs=p.observation(val,test,pieces,trace)
        self.assertTrue(p.accepted(obs))
        self.assertEqual(p.decide([obs,obs],seed,True,"full"),dict(agent="Worker",step=1))
        self.assertEqual(p.decide([obs,obs],seed,True,"closed_choices"),seed["corex"]["decision"])
        no_endpoint=p.observation(dict(val,outcome=dict(step=2,quote="not observed")),test,pieces,trace)
        self.assertFalse(p.accepted(no_endpoint))
        self.assertEqual(p.decide([no_endpoint,no_endpoint],seed,True,"no_endpoint"),obs["choice"])
        self.assertEqual(p.decide([obs,no_endpoint],seed,True,"full"),seed["corex"]["decision"])
        self.assertEqual(p.decide([obs,no_endpoint],seed,True,"one_reader"),obs["choice"])
        missing=p.observation(dict(val,check=dict(step=1,quote="approved BLUE")),test,pieces,trace)
        self.assertFalse(missing["source_ok"])
        self.assertIsNone(p.locator(dict(step=0,quote="repeat"),[dict(step=0,start=0,text="repeat/repeat")]))

    def test_invalid_plan_and_unlabelled_policy(self):
        tr=p.Trace([("A","event A"),("B","event B")],"q")
        seeds={k:dict(decision=None) for k in ("corex","atap")}
        controls=p.tests({"shared":{"claim":False}},seeds,tr)
        self.assertFalse(controls["shared"][1])
        self.assertTrue(controls["fixed"][1])
        self.assertEqual(p.fit([])["routes"],{"same":"shared","different":"between"})


if __name__=="__main__":
    unittest.main()

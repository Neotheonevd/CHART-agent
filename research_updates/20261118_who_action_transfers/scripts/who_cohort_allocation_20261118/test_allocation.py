"""Regression tests for pre-dispatch caps, interrupted transactions and structural abstention."""
from itertools import combinations,permutations,product
from pathlib import Path
import tempfile
import unittest

import allocate as a
import wire_probes


def request(stage,text):
    return a.io.Request.build(stage,{"messages":[{"role":"user","content":text+" JSON"}]})


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=a.HERE)
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"cohort.sqlite"
        self.req=request("seed","first")
        self.post=request("before","next")

    def open(self,calls,tokens):
        book=a.budget.CohortLedger(self.path,calls,tokens,"fixture")
        self.addCleanup(book.close)
        return book

    def test_cap_before_dispatch_and_released_reservation(self):
        book=self.open(2,self.req.reserve+11)
        charges=[]
        def backend(n,r):
            charges.append(r.key)
            return wire_probes.fixture({},tokens=11)
        book.request("a",0,self.req,backend)
        book.request("b",0,self.req,backend)
        with self.assertRaises(a.io.BudgetStop):
            book.request("c",0,self.req,backend)
        self.assertEqual(book.totals(),dict(calls=2,tokens=22,reserved=0,blocked=0))
        self.assertEqual(charges,[self.req.key,self.req.key])
        self.assertEqual(book.request("a",0,self.req,lambda *_:self.fail("cached request was sent")),wire_probes.fixture({},tokens=11))
        with self.assertRaises(a.io.UnresolvedExchange):
            book.request("a",0,request("seed","changed"),backend)

    def test_parallel_worker_reserves_before_transport(self):
        book=self.open(2,self.req.reserve+5)
        other=self.open(2,self.req.reserve+5)
        def backend(n,r):
            self.assertEqual(other.totals()["reserved"],r.reserve)
            with self.assertRaises(a.io.BudgetStop):
                other.request("b",0,self.req,lambda *_:self.fail("dispatched beyond cap"))
            with self.assertRaises(a.io.UnresolvedExchange):
                other.request("a",0,self.req,lambda *_:self.fail("duplicate dispatch"))
            return wire_probes.fixture({},tokens=8)
        book.request("a",0,self.req,backend)
        self.assertEqual(book.inspect("b",0,self.req),"token_cap")

    def test_unknown_is_not_retried_and_overrun_preserves_reported_usage(self):
        book=self.open(5,10000)
        def fail(n,r):
            raise TimeoutError("offline fixture")
        with self.assertRaises(TimeoutError):
            book.request("a",0,self.req,fail)
        self.assertEqual(book.totals(),dict(calls=1,tokens=0,reserved=self.req.reserve,blocked=1))
        with self.assertRaises(a.io.UnresolvedExchange):
            book.request("a",0,self.req,lambda *_:self.fail("unknown retried"))
        with self.assertRaises(a.io.UnresolvedExchange):
            book.request("b",0,self.req,lambda *_:self.fail("unreconciled transaction"))
        with self.assertRaises(a.io.UnresolvedExchange):
            book.accept("a",0,self.req,wire_probes.fixture({},tokens=self.req.reserve+1))
        self.assertEqual(book.totals()["tokens"],self.req.reserve+1)
        self.assertEqual(book.totals()["blocked"],1)

    def test_schedule_resume_has_same_logical_prefix(self):
        book=self.open(4,20000)
        counters=[]
        for repeat in range(2):
            timeline=a.budget.Timeline(book)
            for c,n,r in (("a",0,self.req),("b",0,self.req),("a",1,self.post)):
                raw=timeline.request(c,n,r,lambda *_:wire_probes.fixture({}) if not repeat else self.fail("recharged"))
                self.assertEqual(raw,wire_probes.fixture({}))
                counters.append(timeline.totals()["calls"])
            self.assertEqual(timeline.totals(),book.totals())
        self.assertEqual(counters,[1,2,3,1,2,3])


class FeasibilityTests(unittest.TestCase):
    def test_no_admissible_reader_excluded(self):
        ids=tuple("abc")
        sources={k:dict(step=i,text="original passage "+k) for i,k in enumerate(ids)}
        verified=0
        for first,last in permutations(range(3),2):
            pair=dict(incumbent=first,alternative=last)
            for states in product(range(3),repeat=3):
                common={k:sources[k] for k,i in zip(ids,states) if i==1}
                group={k:sources[k] for k,i in zip(ids,states) if i==2}
                available={**common,**group}
                excluded=a.policy.reader_exclusion(dict(candidate_steps=pair,common_sources=common,read_groups={"a":group}))
                for x,y in combinations(available,2):
                    for left,right in ((x,y),(y,x)):
                        for relation in a.e.native.flow.RELATIONS:
                            for boundary in available if relation=="bypassed_input" else (None,):
                                raw=dict(relation=relation,producer=left,consumer=right,producer_quote=available[left]["text"],
                                    consumer_quote=available[right]["text"],state="source value",finding="Observed a change in the supplied state.")
                                if boundary:
                                    raw.update(boundary=boundary,boundary_quote=available[boundary]["text"])
                                receipt,_=a.e.native.flow.verify_receipt(raw,pair,common,group)
                                coords={v["step"] for v in available.values()}
                                if receipt and receipt["direction"]=="alternative" and {first,last}<=coords:
                                    verified+=1
                                    self.assertIsNone(excluded)
        self.assertGreater(verified,20)

    def test_preservation_blocks_only_facts(self):
        packet=dict(candidate_steps={"incumbent":0,"alternative":1},
                    source_windows={"a":dict(step=0,text="source one"),"b":dict(step=1,text="source two")})
        self.assertIsNone(a.policy.final_exclusion("direct",packet,{"direction":"alternative","handoff":{"status":"preserved"}}))
        self.assertEqual(a.policy.final_exclusion("facts",packet,{"direction":"alternative","handoff":{"status":"preserved"}}),"preserved_handoff")
        self.assertIsNone(a.policy.final_exclusion("facts",packet,{"direction":"alternative"}))
        self.assertIsNotNone(a.policy.final_exclusion("facts",packet,None))


if __name__=="__main__":
    unittest.main()

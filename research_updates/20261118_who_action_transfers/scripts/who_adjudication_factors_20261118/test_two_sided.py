import copy
import unittest

import contracts
from selective_worktree_rules import who_two_sided_review as route


class TwoSidedSourcePath(unittest.TestCase):
    def setUp(self):
        self.pair={"incumbent":1,"alternative":3}
        self.sources={"p":{"step":1,"speaker":"Alpha","text":"Alpha submitted batch RB204."},
                      "c":{"step":3,"speaker":"Beta","text":"Beta accepted batch RB204 and stopped."}}
        self.terminal={"c":self.sources["c"]}
        self.receipt={"relation":"unchanged_input","direction":"incumbent","producer":"p","consumer":"c",
                      "producer_quote":"submitted batch RB204","consumer_quote":"accepted batch RB204","directed":["c"]}

    def inspect(self):
        return route.inspect(self.pair,self.receipt,self.sources,self.terminal,"")

    def test_reversing_names_does_not_change_the_existence_of_the_path(self):
        saved=copy.deepcopy(self.receipt)
        score=self.inspect()
        self.assertTrue(route.promote("paired_terminal",score,True))
        self.pair={"incumbent":3,"alternative":1}
        self.assertEqual(self.inspect(),score)
        self.assertEqual(self.receipt,saved)

    def test_pair_and_terminal_each_matter(self):
        self.pair["alternative"]=5
        proof=self.inspect()
        self.assertFalse(route.promote("paired_terminal",proof,True))
        self.assertTrue(route.promote("terminal_only",proof,True))
        self.pair["alternative"]=3
        self.terminal={}
        proof=self.inspect()
        self.assertTrue(route.promote("pair_only",proof,True))
        self.assertFalse(route.promote("paired_terminal",proof,True))

    def test_text_across_a_later_terminal_can_link_only_distinctive_evidence(self):
        self.sources["t"]={"step":6,"speaker":"Gamma","text":"No refund for RB204."}
        self.terminal={"t":self.sources["t"]}
        self.assertEqual(self.inspect()["terminal"]["kind"],"literal")
        self.assertIsNone(route.inspect(self.pair,self.receipt,self.sources,self.terminal,"Explain RB204")["terminal"])
        self.sources["unrelated"]={"step":0,"speaker":"other","text":"Inventory RB204."}
        self.assertIsNone(self.inspect()["terminal"])

    def test_received_quotes_and_actual_boundaries_are_required(self):
        self.receipt["relation"]="bypassed_input"
        self.assertIsNone(self.inspect())
        self.receipt.update(boundary="c",boundary_quote="accepted batch")
        self.assertIsNotNone(self.inspect())
        self.receipt["producer_quote"]="not in source"
        self.assertIsNone(self.inspect())

    def test_postvote_must_bind_both_sides(self):
        proof=self.inspect()
        raw={"incumbent_span":"p","incumbent_quote":"submitted batch","alternative_span":"c","alternative_quote":"batch RB204"}
        self.assertTrue(route.jointly_cited(proof,raw,self.pair,self.sources))
        raw["alternative_quote"]="and stopped"
        self.assertFalse(route.jointly_cited(proof,raw,self.pair,self.sources))


if __name__=="__main__":
    unittest.main()

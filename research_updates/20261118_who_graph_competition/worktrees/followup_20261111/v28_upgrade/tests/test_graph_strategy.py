from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import graph_strategy as r


class GraphStrategyTests(unittest.TestCase):
    def test_repeated_literal_has_to_appear_on_different_lines(self):
        history = [{"content":"use v27.csv twice v27.csv\nuse v27.csv twice v27.csv"}]
        self.assertEqual(r.context(history, {"step":0}), "other")
        history[0]["content"] += "\nreading v27.csv"
        self.assertEqual(r.context(history, {"step":0}), "repeated_state")

    def test_exploration_balances_outcomes_without_observing_labels(self):
        state=r.initial()
        seen=[]
        for _ in range(6):
            engine=r.route(state,"other",training=True)
            seen.append(engine)
            r.observe(state,"other",engine,"x",None)
        self.assertEqual(seen,["compact","graph"]*3)
        self.assertEqual(r.route(state,"other"),"compact")

    def test_learning_can_replace_the_static_choice(self):
        state=r.initial()
        for _ in range(2):
            r.observe(state,"other","compact","a","b")
            r.observe(state,"other","graph","b","b")
        self.assertEqual(r.route(state,"other"),"graph")
        self.assertEqual(r.route(state,"other",learn=False),"compact")

    def test_unrelated_witness_cannot_veto_a_proof(self):
        state=r.initial()
        for w in ("third","rival","rival"):
            r.observe(state,"other","graph","winner",w,chosen="winner",competitor="rival",kind="other_proof")
        self.assertEqual(state["proof"]["other_proof"],dict(supported=0,contradicted=2))
        self.assertFalse(r.trust(state,"other_proof"))
        self.assertTrue(r.trust(state,"changed_by_source_order"))


if __name__=="__main__":
    unittest.main()

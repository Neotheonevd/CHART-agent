import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "draft_rsi"))
from outcome_review import ARMS, review_head, route_evidence


def source(step, text):
    return {"step": step, "speaker": "Actor" + str(step), "text": text}


class OutcomeReviewTest(unittest.TestCase):
    def setUp(self):
        self.pair = {"incumbent": 1, "alternative": 2}
        self.src = {"r0": source(2, "selected observations.csv"),
                    "r1": source(5, "loaded observations.csv in the final calculation")}
        self.receipt = dict(direction="alternative", relation="changed_input", producer="r0",
                            consumer="r1", producer_quote="selected observations.csv",
                            consumer_quote="loaded observations.csv", directed=["r0"])

    def evidence(self, *endings):
        terminal = {f"t{s['step']}": s for s in endings}
        return route_evidence(self.pair, self.receipt, {**self.src, **terminal}, terminal)

    def test_consumer_at_terminal_requires_the_same_visible_quote(self):
        self.assertEqual(self.evidence(self.src["r1"])["terminal"]["kind"], "observed_terminal_use")
        self.assertIsNone(self.evidence(source(5, "a different suffix from the same step"))["terminal"])

    def test_later_exact_identifier_and_offsets(self):
        end = source(8, "used observations.csv")
        item = self.evidence(end)["terminal"]
        self.assertEqual(item["kind"], "repeated_literal")
        a, b = item["terminal_offsets"]
        self.assertEqual(end["text"][a:b], "observations.csv")
        self.src["unrelated"] = source(4, "also mentions observations.csv")
        self.assertIsNone(self.evidence(end)["terminal"])

    def test_phrase_requires_distinctive_words(self):
        self.src["r1"]["text"] = self.receipt["consumer_quote"] = "black walnut flooring sample"
        self.assertEqual(self.evidence(source(8, "Black walnut flooring sample failed."))["terminal"]["kind"], "repeated_phrase")
        self.src["r1"]["text"] = self.receipt["consumer_quote"] = "from the final answer"
        self.assertIsNone(self.evidence(source(8, "from the final answer"))["terminal"])

    def test_no_backwards_link_or_repair_of_missing_endpoints(self):
        self.assertIsNone(self.evidence(source(4, self.src["r1"]["text"]))["terminal"])
        self.receipt["consumer_quote"] = "not in the window"
        self.assertIsNone(self.evidence(self.src["r1"])["edge"])

    def test_negating_opponent_does_not_create_positive_edge(self):
        self.receipt["relation"] = "bypassed_input"
        self.assertIsNone(self.evidence(self.src["r1"])["edge"])
        self.receipt["relation"] = "changed_input"
        self.receipt["direction"] = "incumbent"
        self.assertIsNone(self.evidence(self.src["r1"])["edge"])

    def test_independent_choice_binds_consumer_and_directed_witness(self):
        self.receipt["relation"] = "own_decision"
        self.assertIsNone(self.evidence(self.src["r1"])["edge"])
        self.pair["alternative"] = 5
        self.assertTrue(self.evidence(self.src["r1"])["edge"])
        self.receipt["directed"] = []
        self.assertIsNone(self.evidence(self.src["r1"])["edge"])

    def test_routes_for_reached_edge_and_absence(self):
        hit = self.evidence(self.src["r1"])
        edge = self.evidence(source(9, "independent conclusion"))
        none = {"edge": None, "terminal": None}
        self.assertEqual([review_head(a, hit) for a in ARMS],
                         ["direct", "direct", "separate", "facts", "direct", "separate"])
        self.assertEqual([review_head(a, edge) for a in ARMS[:3]], ["facts", "direct", "facts"])
        self.assertEqual([review_head(a, none) for a in ARMS[:3]], ["facts"] * 3)
        with self.assertRaises(ValueError):
            review_head("unknown", none)


if __name__ == "__main__":
    unittest.main()

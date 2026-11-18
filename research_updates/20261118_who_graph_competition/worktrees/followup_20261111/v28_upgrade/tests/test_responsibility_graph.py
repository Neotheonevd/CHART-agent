import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from draft_rsi import responsibility_graph as graph


def node(source, quote, role, actor=None, side=None):
    return dict(source=source, quote=quote, role=role, actor=actor, candidate=side, state=quote)


def edge(inputs, output, source, quote, relation="used"):
    return dict(inputs=inputs, output=output, source=source, quote=quote, relation=relation)


def fixture():
    sources = {
        "a": dict(step=0, speaker="Maker", offset=40, text="selects red value\ncomputes wrong value"),
        "b": dict(step=1, speaker="Relay", offset=7, text="repeats wrong value"),
        "c": dict(step=2, speaker="Reporter", offset=0, text="Final answer is 1.445 units."),
    }
    packet = dict(sources=sources, candidates={"c0": dict(step=1, agent="Relay"), "c1": dict(step=0, agent="Maker")})
    nodes = {"f0": node("a", "selects red value", "authored", "Maker", "c1"),
             "f1": node("a", "computes wrong value", "state"),
             "f2": node("b", "repeats wrong value", "relay", "Relay", "c0"),
             "f3": node("c", "1.445 units", "state"),
             "o0": node("c", "Final answer is 1.445 units.", "observed_outcome")}
    flat = dict(nodes=nodes, edges=[edge(["f1"], "f2", "b", nodes["f2"]["quote"]),
                                   edge(["f2"], "f3", "c", nodes["f3"]["quote"])])
    raw = dict(edges=[edge(["f0"], "f1", "a", nodes["f1"]["quote"], "transformed")])
    return packet, flat, raw


class ResponsibilityGraphTests(unittest.TestCase):
    def test_propagated_action_needs_both_original_character_bindings(self):
        p, f, r = fixture()
        result = graph.compare(p, f, r)
        self.assertEqual((result["side"], result["status"]), ("c1", "unique_disconnection"))
        self.assertEqual(result["evidence"]["c1"]["citation"]["start"], 40)
        self.assertIsNone(graph.compare(p, f, r, within=False)["side"])
        self.assertIsNone(graph.compare(p, f, r, nested=False)["side"])

    def test_reversed_ambiguous_or_unrelated_consumer_cannot_restore_edge(self):
        p, f, r = fixture()
        original = copy.deepcopy(p["sources"]["a"])
        for text in ("computes wrong value then selects red value",
                     "selects red value selects red value computes wrong value"):
            p["sources"]["a"]["text"] = text
            self.assertEqual(graph.same_event_edges(p, r, f), [])
        p["sources"]["a"] = original
        r["edges"][0]["quote"] = "selects red value"
        self.assertEqual(graph.same_event_edges(p, r, f), [])

    def test_same_step_different_outcome_state_stays_disconnected(self):
        p, f, r = fixture()
        p["sources"]["c"]["text"] = "Observed red level. Final answer is 1.445 units."
        f["nodes"]["f3"]["quote"] = "Observed red level"
        self.assertIsNone(graph.compare(p, f, r)["side"])

    def test_joint_inputs_survive_as_a_joint_explanation(self):
        p, f, r = fixture()
        f["nodes"]["f2"]["role"] = "executed"
        f["edges"] = [edge(["f1", "f2"], "f3", "c", "1.445 units")]
        result = graph.compare(p, f, r)
        self.assertEqual(result["status"], "both_disconnect")
        self.assertIsNone(result["side"])
        self.assertEqual(graph.compare(p, f, r, compete=False)["side"], "c1")

    def test_alternative_proof_preserves_the_outcome_after_one_deletion(self):
        p, f, r = fixture()
        f["nodes"]["f2"]["role"] = "executed"
        f["edges"] = [edge(["f1"], "f3", "c", "1.445 units"), edge(["f2"], "f3", "c", "1.445 units")]
        result = graph.compare(p, f, r)
        self.assertFalse(any(x["disconnects"] for x in result["evidence"].values()))

    def test_supersession_starts_an_independent_observed_state(self):
        p, f, r = fixture()
        f["edges"][0]["relation"] = "replaced"
        f["nodes"]["f2"]["role"] = "executed"
        self.assertEqual(graph.compare(p, f, r)["side"], "c0")

    def test_actor_and_source_are_bound_even_when_pair_order_is_reversed(self):
        p, f, r = fixture()
        p["candidates"]["c0"], p["candidates"]["c1"] = p["candidates"]["c1"], p["candidates"]["c0"]
        f["nodes"]["f0"]["candidate"] = "c0"
        f["nodes"]["f2"]["candidate"] = "c1"
        self.assertEqual(graph.compare(p, f, r)["side"], "c0")
        p["sources"]["a"]["speaker"] = "Other"
        self.assertIsNone(graph.compare(p, f, r)["side"])
        f["nodes"]["f0"]["quote"] = "Maker: selects red value"
        p["sources"]["a"]["text"] = "Maker: selects red value\ncomputes wrong value"
        self.assertEqual(graph.compare(p, f, r)["evidence"]["c0"]["citation"]["binding"], "embedded_signature")

    def test_later_joint_input_cannot_be_folded_into_an_earlier_step(self):
        p, f, r = fixture()
        r["edges"][0]["inputs"].append("f2")
        self.assertEqual(graph.same_event_edges(p, r, f), [])


if __name__ == "__main__":
    unittest.main()

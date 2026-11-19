import json
import unittest

import source_transfer as method


class TransferChecks(unittest.TestCase):
    def setUp(self):
        self.tax = {"categories": ["Goal Deviation", "Resource Not Found"], "definitions": {}}
        texts = ["The request contains the required item.", "First claim is recorded. Separate later remark.",
                 "404 resource not found.", "The tool submitted one item."]
        self.events = [dict(span_id=f"s{i}", name=f"Step {i}", content=t) for i, t in enumerate(texts)]
        slices = [[0, 0, len(texts[0])], [1, 0, 24], [2, 0, len(texts[2])], [3, 0, len(texts[3])], [1, 25, len(texts[1])]]
        self.d = dict(atoms=slices, nodes=[[None, [["step_return", [0]]]], [0, [["model_output", [1, 4]]]],
                                           [0, [["tool_return", [2]]]], [0, [["step_return", [3]]]]],
                      kinds=["CHAIN", "LLM", "TOOL", "CHAIN"], draft=[[1, 0]], leads=[], endpoints=[], draft_quotes=[[0, 24]])
        self.citations = [[0, 24]]
        self.challenge = dict(draft_id=0, at=1, witness=0, basis="misattributed")

    def decision(self, raw, variant="full"):
        return method.decide(self.d, self.citations, self.events, self.tax, raw, True, variant)

    def test_transfer_needs_a_surviving_destination(self):
        raw = {"challenges": [self.challenge]}
        self.assertEqual(self.decision(raw)[0], [("s1", "Goal Deviation")])
        self.assertEqual(self.decision(raw, "no_transfer_check")[0], [])
        self.d["draft"].append([0, 0])
        self.citations.append([0, 10])
        self.assertEqual(self.decision(raw)[0], [("s0", "Goal Deviation")])
        raw["challenges"].append(dict(draft_id=1, at=0, witness=1, basis="misattributed"))
        self.assertEqual(len(self.decision(raw)[0]), 2)

    def test_contradiction_intersects_the_initial_evidence(self):
        positive = dict(self.challenge, basis="contradicted")
        self.assertEqual(self.decision({"challenges": [positive]})[0], [])
        different = {"challenges": [dict(positive, at=4)]}
        self.assertEqual(len(self.decision(different)[0]), 1)
        self.assertEqual(self.decision(different, "no_prior_overlap")[0], [])
        self.citations = [[0, 5]]
        self.assertEqual(len(self.decision({"challenges": [positive]})[0]), 1)

    def test_confirmed_pairs_and_positive_execution_failure(self):
        extra = dict(at=0, category="Goal Deviation", basis="introduces", witness=3)
        direct = dict(at=2, category="Resource Not Found", basis="direct")
        raw = {"additions": [extra, direct]}
        self.assertEqual(len(self.decision(raw)[0]), 2)
        self.assertEqual(len(self.decision(raw, "no_nomination_screen")[0]), 3)
        self.d["leads"] = [[0, 0]]
        self.assertEqual(len(self.decision(raw)[0]), 3)

    def test_joint_additions_pass_together(self):
        raw = {"joint": [dict(left=dict(at=0, category="Goal Deviation"),
                              right=dict(at=2, category="Resource Not Found"), outcome=3)]}
        self.d["leads"] = [[0, 0]]
        self.assertEqual(len(self.decision(raw)[1]), 0)
        self.d["leads"].append([2, 1])
        self.assertEqual(len(self.decision(raw)[1]), 2)
        self.assertEqual(len(self.decision(raw, "no_joint")[1]), 0)

    def test_bare_request_and_prior_source_offsets(self):
        original = method.policy.materialize(self.d, self.events, self.tax, "indexed_no_endpoint")[0]
        self.assertEqual(method.build(self.d, self.citations, self.events, self.tax, False)[0], original)
        req, _, atoms, _ = method.build(self.d, self.citations, self.events, self.tax, True)
        src = json.loads(req["messages"][1]["content"])["draft"][0]["prior_support_indices"]
        self.assertEqual("".join(atoms[i]["text"] for i in src), self.events[1]["content"][:24])


if __name__ == "__main__":
    unittest.main()

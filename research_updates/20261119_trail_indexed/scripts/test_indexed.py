import unittest

import indexed_policy as policy
from location_protocol import mapped_pairs


class IndexedAdjudication(unittest.TestCase):
    def setUp(self):
        self.t = {"categories": ["Formatting Errors", "Resource Not Found", "Goal Deviation"], "definitions": {}}
        texts = ["The recorded task asks for two entries.", "The agent initiated the request.", "404 resource not found.", "One entry was finally submitted."]
        names = ["Step 1", "LiteLLMModel.__call__", "ExampleTool", "FinalAnswerTool"]
        self.e = [dict(span_id=f"span{i}", name=n, content=s) for i, (n, s) in enumerate(zip(names, texts))]
        self.d = dict(atoms=[[i, 0, len(s)] for i, s in enumerate(texts)], nodes=[[None, [["step_return", [0]]]],
            [0, [["model_output", [1]]]], [0, [["tool_return", [2]]]], [0, []]], kinds=["CHAIN", "LLM", "TOOL", "TOOL"],
            endpoints=[["answer_tool_argument", [3]]], draft=[[1, 2]], leads=[], draft_quotes=[[0, len(texts[1])]])

    def call(self, result, mode="indexed", variation="full"):
        return policy.decide(self.d, self.e, self.t, mode, result, variation)

    def test_challenge_requires_other_local_source(self):
        c = dict(draft_id=0, at=1, witness=1, basis="misattributed")
        self.assertIn(("span1", "Goal Deviation"), self.call({"challenges": [c]})[0])
        self.assertEqual(self.call({"challenges": [dict(c, witness=0)]})[0], [])

    def test_explicit_return_and_inaccessible_endpoint(self):
        direct = dict(at=2, category="Resource Not Found", basis="direct")
        proposed = {"additions": [direct, dict(at=3, witness=1, category="Formatting Errors", basis="introduces")]}
        self.assertEqual(len(self.call(proposed)[0]), 3)
        self.assertEqual(len(self.call(proposed, "indexed_no_endpoint")[0]), 2)
        self.assertFalse(self.call({"additions": [dict(direct, at=1)]})[1])

    def test_atomic_joint_members_and_prior_ablation(self):
        group = dict(left=dict(at=0, category="Goal Deviation"), right=dict(at=2, category="Resource Not Found"), outcome=3)
        self.assertEqual(len(self.call({"joint": [group]})[1]), 2)
        self.assertEqual(len(self.call({"joint": [dict(group, outcome=2)]})[1]), 0)
        self.assertEqual(len(self.call({"joint": [group]}, variation="no_joint")[1]), 0)

    def test_field_text_is_preserved(self):
        text = ("A recorded decision.\nAnother observation follows. " * 16).strip()
        spans = list(policy.pieces(text))
        self.assertEqual("".join(text[a:b] for a, b in spans), text)
        self.assertTrue(all(a < b for a, b in spans))

    def test_secondary_span_projection(self):
        pairs = [("span0", "Goal Deviation"), ("span0", "Resource Not Found"), ("span2", "Formatting Errors")]
        mapped, moved = mapped_pairs(pairs, self.d, self.e)
        self.assertEqual(len(moved), 3)
        self.assertEqual(set(mapped), {("span1", "Goal Deviation"), ("span2", "Resource Not Found"), ("span1", "Formatting Errors")})


if __name__ == "__main__":
    unittest.main()

import unittest

import contracts as rules


class ReviewContracts(unittest.TestCase):
    def test_two_prompt_shapes_on_same_reader_receipt(self):
        packet = dict(candidate_steps={"incumbent": 1, "alternative": 2},
                      hypothesis="A change was adopted", reader_receipt={"relation": "changed_input"})
        _, direct = rules.final_request("direct", packet)
        _, joint = rules.final_request("compare_facts", packet)
        prompt, separate = rules.final_request("separate_facts", packet)
        self.assertIs(joint, packet)
        self.assertIs(direct, packet)
        self.assertEqual(separate, {k:v for k,v in packet.items() if k != "hypothesis"})
        self.assertIn(rules.flow.FACT_SEPARATE, prompt)
        self.assertIn("hypothesis", packet)

    def test_eight_conditions_and_original_endpoints(self):
        self.assertEqual(len({c.name for c in rules.CONTRACTS}), 8)
        for c in rules.CONTRACTS:
            self.assertEqual(rules.select_head(c,"facts"), "compare_facts" if c.compare else "separate_facts")
            expected = "direct" if c.route_direct else rules.select_head(c,"facts")
            self.assertEqual(rules.select_head(c,"direct"), expected)
        self.assertEqual(rules.select_head(rules.DEFAULT,"direct"),"direct")
        self.assertEqual(rules.select_head(rules.LEGACY_SEPARATE,"direct"),"separate_facts")

    def test_same_direct_vote_can_be_denied_only_by_relation(self):
        pair = {"incumbent": 1, "alternative": 2}
        sources = {"old": {"step":1,"text":"The package was packed."},
                   "new": {"step":2,"text":"The address was changed."}}
        raw = dict(selected="alternative", incumbent_span="old", incumbent_quote="package was packed",
                   alternative_span="new", alternative_quote="address was changed", reason="A different address was used.")
        args = ("direct",raw,{"candidate_steps":pair})
        opened = rules.admit(*args, {"relation":"changed_input"}, sources, {}, False)
        blocked = rules.admit(*args, {"relation":"changed_input"}, sources, {}, True)
        bypass = rules.admit(*args, {"relation":"bypassed_input"}, sources, {}, True)
        self.assertTrue(opened[0])
        self.assertFalse(blocked[0])
        self.assertEqual(blocked[2], opened[1])
        self.assertEqual(bypass,opened)

    def test_model_must_cite_each_eligible_source_even_when_gate_is_open(self):
        pair = {"incumbent": 1, "alternative": 2}
        result = rules.admit("direct", {"selected":"alternative"}, {"candidate_steps":pair},
                             {"relation":"bypassed_input"}, {}, {}, False)
        self.assertEqual(result[0], {})
        self.assertEqual(result[1], "unbound_direct_choice")


if __name__ == "__main__":
    unittest.main()

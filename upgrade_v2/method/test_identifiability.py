import unittest
from method.identifiability import (
    Hypothesis, Prediction, Probe, Update, choose_probe, observe,
    signature_classes, choose_robust_update,
)


class IdentifiabilityTests(unittest.TestCase):
    def setUp(self):
        # Both explanations predict successful recovery. A local observation,
        # not recovery alone, is needed to discriminate the mechanisms.
        self.models = [
            Hypothesis("source_repaired", {
                "rerun": Prediction(frozenset({"recovered"}), True),
                "read_local": Prediction(frozenset({"source_corrected"}), True)}),
            Hypothesis("downstream_compensation", {
                "rerun": Prediction(frozenset({"recovered"}), True),
                "read_local": Prediction(frozenset({"source_still_wrong"}), True)}),
        ]

    def test_success_alone_preserves_competing_responsibility(self):
        result = observe(self.models, "rerun", "recovered", execution_verified=True)
        self.assertEqual(2, len(result["survivors"]))
        self.assertFalse(result["unique_under_audited_model"])
        self.assertEqual([["source_repaired", "downstream_compensation"]],
                         signature_classes(self.models, ["rerun"]))

    def test_probe_targets_disagreement_instead_of_repeat_success(self):
        selected = choose_probe(self.models, [Probe("rerun", 1), Probe("read_local", 2)], 2)
        self.assertEqual("read_local", selected["probe"])
        result = observe(self.models, "read_local", "source_still_wrong", execution_verified=True)
        self.assertEqual(["downstream_compensation"], [h.id for h in result["survivors"]])

    def test_unverified_llm_prediction_cannot_eliminate(self):
        models = [Hypothesis(h.id, {"p": Prediction(frozenset({h.id}), False)}) for h in self.models]
        result = observe(models, "p", "other", execution_verified=True)
        self.assertEqual(2, len(result["survivors"]))
        self.assertFalse(result["model_misspecified"])

    def test_failed_execution_is_not_counterevidence(self):
        result = observe(self.models, "read_local", "missing", execution_verified=False)
        self.assertEqual(2, len(result["survivors"]))

    def test_unexpected_audited_outcome_requests_model_expansion(self):
        result = observe(self.models, "read_local", "both_faults", execution_verified=True)
        self.assertTrue(result["model_misspecified"])
        self.assertFalse(result["unique_under_audited_model"])

    def test_budget_can_force_no_identifying_probe(self):
        self.assertIsNone(choose_probe(self.models, [Probe("read_local", 2)], 1))

    def test_robust_update_does_not_bet_on_one_unidentified_cause(self):
        updates = [
            Update("change_D", {"source_repaired": 1, "downstream_compensation": -1}, 1, True),
            Update("inspect_adoption", {"source_repaired": 0.2, "downstream_compensation": 0.3}, 1, True),
        ]
        self.assertEqual("inspect_adoption", choose_robust_update(self.models, updates)["update"])

    def test_unknown_or_unaudited_gain_is_not_a_promotion_certificate(self):
        partial = Update("partial", {"source_repaired": 1}, 0, True)
        claimed = Update("claimed", {h.id: 1 for h in self.models}, 0, False)
        self.assertIsNone(choose_robust_update(self.models, [partial, claimed]))

    def test_interaction_hypothesis_changes_admissible_update(self):
        models = self.models + [Hypothesis("joint_failure", {})]
        update = Update("looks_good", {h.id: 1 for h in self.models}, 0, True)
        self.assertIsNone(choose_robust_update(models, [update]))

    def test_reject_nonfinite_costs_and_duplicate_names(self):
        with self.assertRaises(ValueError):
            Probe("x", float("nan"))
        with self.assertRaises(ValueError):
            choose_probe([self.models[0], self.models[0]], [], 1)


if __name__ == "__main__":
    unittest.main()

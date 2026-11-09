import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    from .corex_runtime import (Evaluation, Limits, Observation, Proposal, Runtime,
                               State, digest, relay)
    from .demo import ScriptedProposer, SyntheticEvaluator
except ImportError:
    from corex_runtime import (Evaluation, Limits, Observation, Proposal, Runtime,
                              State, digest, relay)
    from demo import ScriptedProposer, SyntheticEvaluator


def proposal(target="R", changes=None, name="test"):
    return Proposal(name, target, {"propagate_correction": True} if changes is None else changes,
                    "A locally applied fix was not propagated", "Diagnosis itself is wrong",
                    "Change exactly one policy field", {"name": "task_recovered", "expected": True})


class FixedProposer:
    def __init__(self, value):
        self.value = value

    def propose(self, view):
        return replace(self.value, used_u_hash=view.state.u_hash)


class RuntimeTests(unittest.TestCase):
    def test_updated_U_really_controls_next_round(self):
        runtime = Runtime(State.create(), ScriptedProposer(), SyntheticEvaluator())
        result = runtime.run()
        self.assertEqual([r["proposal"]["target"] for r in result["records"] if "proposal" in r], ["U", "R"])
        first, second = result["records"][:2]
        self.assertTrue(first["accepted"])
        self.assertNotEqual(first["executed_u_hash"], second["executed_u_hash"])
        self.assertEqual(first["candidate_u_hash"], second["executed_u_hash"])
        self.assertTrue(second["changed_meta_strategy_executed"])
        self.assertTrue(first["prediction_check"]["matches"])
        self.assertFalse(result["scientific_recursive_gain_demonstrated"])

    def test_only_task_component_change_is_not_meta_recursion(self):
        runtime = Runtime(State.create(), FixedProposer(proposal()), SyntheticEvaluator(), Limits(1, 2))
        result = runtime.run()
        self.assertTrue(result["records"][0]["accepted"])
        self.assertFalse(result["meta_strategy_changed"])
        self.assertFalse(result["changed_meta_strategy_executed"])

    def test_scorer_and_budget_cannot_be_patched(self):
        for target, changes in (("scorer", {"score": 1}), ("budget", {"max": 100}), ("U", {"max_evaluations": 100})):
            with self.subTest(target=target):
                runtime = Runtime(State.create(), FixedProposer(proposal(target, changes)), SyntheticEvaluator(), Limits(1, 2))
                original = runtime.state.hash
                result = runtime.run()
                self.assertFalse(result["records"][0]["accepted"])
                self.assertEqual(runtime.state.hash, original)
                self.assertEqual(result["calls"]["evaluations"], 1)

    def test_local_effect_recovery_and_responsibility_are_separate(self):
        evaluator = SyntheticEvaluator()
        local = evaluator.evaluate(State.create()).observations[0]
        self.assertTrue(local.local_effect_verified)
        self.assertFalse(local.task_recovered)
        self.assertTrue(local.responsibility_supported)
        policies = State.create().policies
        policies["D"]["evidence_scope"] = "terminal"
        compensation = evaluator.evaluate(State.create(policies)).observations[0]
        self.assertTrue(compensation.task_recovered)
        self.assertFalse(compensation.responsibility_supported)

    def test_failed_candidate_rolls_back_without_budget_refund(self):
        class BrokenEvaluator(SyntheticEvaluator):
            def evaluate(self, state):
                if state.generation:
                    raise RuntimeError("fixture failed")
                return super().evaluate(state)
        runtime = Runtime(State.create(), FixedProposer(proposal()), BrokenEvaluator(), Limits(1, 2))
        original = runtime.state.hash
        result = runtime.run()
        self.assertEqual(runtime.state.hash, original)
        self.assertFalse(result["records"][0]["accepted"])
        self.assertEqual(result["calls"]["evaluations"], 2)

    def test_U_not_promoted_from_task_score_alone(self):
        class NoMetaEvidence(SyntheticEvaluator):
            def evaluate(self, state):
                value = super().evaluate(state)
                return Evaluation(float(state.generation > 0), 0.0, value.observations, "fixture")
        runtime = Runtime(State.create(), ScriptedProposer(), NoMetaEvidence(), Limits(1, 2))
        result = runtime.run()
        self.assertFalse(result["records"][0]["accepted"])
        self.assertFalse(result["meta_strategy_changed"])

    def test_noop_and_duplicate_proposals_rejected(self):
        runtime = Runtime(State.create(), FixedProposer(proposal()), SyntheticEvaluator(), Limits(2, 3))
        result = runtime.run()
        self.assertTrue(result["records"][0]["accepted"])
        self.assertFalse(result["records"][1]["accepted"])
        self.assertIn("Duplicate", result["records"][1]["error"])

    def test_checkpoint_restores_same_control_path_and_checks_constraints(self):
        limits = Limits(4, 5)
        runtime = Runtime(State.create(), ScriptedProposer(), SyntheticEvaluator(), limits)
        runtime.step()
        saved = runtime.checkpoint()
        resumed = Runtime.restore(saved, ScriptedProposer(), SyntheticEvaluator(), limits)
        self.assertEqual(runtime.run(), resumed.run())
        bad = copy.deepcopy(saved)
        bad["payload"]["state"]["generation"] += 1
        with self.assertRaises(ValueError):
            Runtime.restore(bad, ScriptedProposer(), SyntheticEvaluator(), limits)
        with self.assertRaises(ValueError):
            Runtime.restore(saved, ScriptedProposer(), SyntheticEvaluator(), Limits(10, 20))

    def test_runtime_does_not_call_network_or_legacy_code(self):
        with patch("socket.socket", side_effect=AssertionError("network forbidden")):
            result = Runtime(State.create(), ScriptedProposer(), SyntheticEvaluator()).run()
        self.assertEqual(result["calls"]["network_calls_by_kernel"], 0)

    def test_relay_starts_with_same_D_R_and_budget(self):
        result = relay(State.create(), {"old": {"failure_analysis": "outcome_only"},
                      "new": {"failure_analysis": "effect_first"}},
                       ScriptedProposer, SyntheticEvaluator, Limits(1, 2))
        old, new = result["reports"]["old"], result["reports"]["new"]
        self.assertEqual(old["calls"], new["calls"])
        self.assertNotEqual(old["initial_u_hash"], new["initial_u_hash"])
        self.assertEqual(old["records"][0]["proposal"]["target"], "U")
        self.assertEqual(new["records"][0]["proposal"]["target"], "R")

    def test_frozen_evaluator_change_rejected(self):
        class MutableEvaluator:
            altered = False

            @property
            def fingerprint(self):
                return digest({"changed": self.altered})

            def evaluate(self, state):
                return SyntheticEvaluator().evaluate(state)
        evaluator = MutableEvaluator()
        runtime = Runtime(State.create(), ScriptedProposer(), evaluator)
        evaluator.altered = True
        with self.assertRaises(RuntimeError):
            runtime.run()

    def test_unknown_responsibility_prediction_remains_unresolved(self):
        class UnknownSupport(SyntheticEvaluator):
            def evaluate(self, state):
                result = super().evaluate(state)
                row = result.observations[0]
                return Evaluation(result.task_score, result.meta_score, (Observation(
                    row.task_id, row.local_effect_verified, row.task_recovered, None, row.note),), "fixture")
        value = Proposal("unknown", "R", {"propagate_correction": True}, "Check use", "Check source",
                         "Recompute", {"name": "responsibility_supported", "expected": True})
        result = Runtime(State.create(), FixedProposer(value), UnknownSupport(), Limits(1, 2)).run()
        self.assertTrue(result["records"][0]["accepted"])
        self.assertEqual(result["records"][0]["prediction_check"]["status"], "unresolved")
        self.assertIsNone(result["records"][0]["prediction_check"]["matches"])

    def test_candidate_cannot_change_evaluation_denominator(self):
        class ShrinkingEvaluator(SyntheticEvaluator):
            def evaluate(self, state):
                result = super().evaluate(state)
                if not state.generation:
                    row = Observation("additional-case", True, False, None, "No hidden label")
                    return Evaluation(result.task_score, result.meta_score, result.observations + (row,), "fixture")
                return result
        runtime = Runtime(State.create(), FixedProposer(proposal()), ShrinkingEvaluator(), Limits(1, 2))
        result = runtime.run()
        self.assertFalse(result["records"][0]["accepted"])
        self.assertIn("denominator", result["records"][0]["error"])

    def test_private_score_not_in_provider_view(self):
        class InspectingProposer:
            def propose(self, view):
                self.history = view.history
                return None
        provider = InspectingProposer()
        Runtime(State.create(), provider, SyntheticEvaluator()).run()
        self.assertNotIn("private_scores", str(provider.history))
        self.assertNotIn("meta_score", str(provider.history))

    def test_policy_copy_does_not_mutate_state(self):
        state = State.create()
        exposed = state.policies
        exposed["R"]["propagate_correction"] = True
        self.assertFalse(state.policies["R"]["propagate_correction"])
        with self.assertRaises(ValueError):
            State.create({"D": {"evidence_scope": "full"}, "R": {"propagate_correction": 1},
                          "U": {"failure_analysis": "outcome_only"}})

    def test_provider_must_acknowledge_current_U(self):
        class StaleProposer:
            def propose(self, view):
                return proposal()
        runtime = Runtime(State.create(), StaleProposer(), SyntheticEvaluator(), Limits(1, 2))
        result = runtime.run()
        self.assertFalse(result["records"][0]["accepted"])
        self.assertIn("meta-policy", result["records"][0]["error"])


if __name__ == "__main__":
    unittest.main()

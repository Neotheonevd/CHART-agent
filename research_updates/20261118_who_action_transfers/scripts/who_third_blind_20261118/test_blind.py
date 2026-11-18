import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deploy_who_blind_third as deployed

policy, roles = deployed.policy, deployed.roles


class IndependentStep(unittest.TestCase):
    def parts(self, repeated=False):
        history = [dict(name="Researcher", content="The initial instructions require a check of the daily file."),
                   dict(name="Analyst", content="I selected shipment RB204 after opening the order ledger."),
                   dict(name="Analyst", content="The warehouse accepted the scheduled delivery."),
                   dict(name="Tool", content="Shipment RB204 appears in the log." if repeated else "Saved.")]
        public = dict(history=history, question="Which parcel was ordered?", reference_task_answer="Twelve")
        trace = roles.text.Trace(public, {i:dict(recorded_speaker=v["name"]) for i,v in enumerate(history)})
        return trace, public, [dict(decision=trace.coord(1), cite=trace.cite(trace.units[1][0]))]

    def test_unique_evidence_binds_a_span_in_the_named_authored_action(self):
        trace, public, pool = self.parts()
        view = policy.inspect_view(trace, public, pool, dict(predicted_step="1", predicted_agent="Analyst"),
                                   "The selected identifier was RB204.")
        mark = policy.select(view, "exclusive")
        cite = mark["cite"]
        self.assertEqual(public["history"][1]["content"][cite["start"]:cite["end"]], "RB204")
        self.assertEqual(policy.select(view, "anchored"), mark)
        self.assertIsNone(policy.select(view, "retain"))

    def test_reporting_the_same_identifier_elsewhere_weakens_specificity(self):
        trace, public, pool = self.parts(repeated=True)
        found = policy.inspect_view(trace, public, pool, dict(predicted_step="1", predicted_agent="Analyst"), "RB204.")
        self.assertTrue(found["supported"])
        self.assertIsNone(found["exclusive"])
        self.assertIsNone(found["relocated"])

    def test_wrong_number_and_wrong_speaker_are_different(self):
        trace, public, pool = self.parts()
        wrong_step = policy.inspect_view(trace, public, pool, dict(predicted_step="2", predicted_agent="Analyst"), "RB204")
        self.assertIsNone(wrong_step["selected"])
        self.assertEqual(policy.select(wrong_step, "actor_anchored")["decision"], trace.coord(1))
        wrong_actor = policy.inspect_view(trace, public, pool, dict(predicted_step="1", predicted_agent="Researcher"), "RB204")
        self.assertIsNone(policy.select(wrong_actor, "actor_anchored"))

    def test_reference_answer_cannot_be_unique_trace_evidence(self):
        trace, public, pool = self.parts()
        public["reference_task_answer"] = "RB204"
        view = policy.inspect_view(trace, public, pool, dict(predicted_step="1", predicted_agent="Analyst"), "RB204")
        self.assertTrue(view["supported"])
        self.assertIsNone(view["exclusive"])

    def test_view_choice_only_observes_anchored_confirmation(self):
        learner = policy.ViewExperience()
        self.assertEqual(learner.best(), "indexed")
        learner.observe("indexed", False)
        learner.observe("original", True)
        self.assertEqual(learner.best(), "original")
        self.assertEqual(learner.snapshot(), {"indexed":[0,1], "original":[1,1]})

    def test_reserves_only_unspent_resources_after_actual_seeds(self):
        caps = dict(calls=100, tokens=1000)
        self.assertEqual(policy.base_limits(caps, dict(calls=20,tokens=200), 8), dict(calls=90,tokens=900))
        self.assertEqual(policy.base_limits(caps, dict(calls=20,tokens=200), 0), caps)
        with self.assertRaises(ValueError):
            policy.base_limits(caps, dict(calls=21,tokens=1001), 8)


if __name__ == "__main__":
    unittest.main()

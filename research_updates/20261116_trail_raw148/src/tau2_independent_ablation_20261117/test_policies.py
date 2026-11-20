"""Check that each arm removes one mechanism rather than disabling the pipeline."""
import unittest
import policies as V
from adapter import PlannerExperience, PROFILE, ROOT, checkpoint, unpack
from test_obligation import fixture, assistant, user


class PolicyTests(unittest.TestCase):
    def test_each_variant_disables_exactly_one_mechanism(self):
        for name, flags in V.FLAGS.items():
            if name != 'full':
                self.assertEqual(sum(not enabled for enabled in flags), 1)

    def test_full_is_behaviorally_equal_to_frozen_candidate(self):
        history = fixture()
        with V.O.active():
            expected = V.I.checks.next_check(history)
            facts = V.I.checks.revision_for(history, 'mms').facts
        with V.active('full'):
            self.assertEqual(V.I.checks.next_check(history), expected)
            self.assertEqual(V.I.checks.revision_for(history, 'mms').facts, facts)

    def test_no_action_keeps_facts_and_progress(self):
        with V.active('no_permission_action'):
            revision = V.I.checks.revision_for(fixture(), 'mms')
            self.assertEqual(revision.facts['permissions'][1], 'partial')
            self.assertEqual(revision.stalled_probes, ('permissions',))
            self.assertIsNone(V.I.checks.next_check(fixture()))

    def test_no_facts_restores_upstream_fact_result_but_keeps_monitor(self):
        history = fixture()
        expected = V.I.ORIGINAL_REVISION(history, 'mms').facts
        with V.active('no_permission_facts'):
            revision = V.I.checks.revision_for(history, 'mms')
            self.assertEqual(revision.facts, expected)
            self.assertEqual(revision.permission_probe_progress['current_states']['sms'], 'unknown')
            self.assertEqual(revision.stalled_probes, ('permissions',))

    def test_no_progress_preserves_unknown_and_action_module(self):
        history = fixture()
        path = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01/task_97ff8a8c6c8b577d/full_learning'
        stream = PlannerExperience(PROFILE)
        vars(stream).update(unpack(checkpoint(path)['before']['state']))
        with V.active('no_progress_guard'):
            revision = V.I.checks.revision_for(history, 'mms')
            self.assertEqual(revision.facts['permissions'][1], 'partial')
            self.assertEqual(revision.stalled_probes, ())
            self.assertTrue(revision.permission_probe_progress['stalled'])
            self.assertIs(V.I.planner.propose_probe, V.ORIGINAL_PROBE)
            self.assertEqual(V.I.planner.propose_probe(revision, stream)[0], 'permissions')
        self.assertTrue(V.FLAGS['no_progress_guard'][3])

    def test_no_unanswered_keeps_other_mechanisms_on_recorded_partial(self):
        with V.active('no_unanswered_followup'):
            revision = V.I.checks.revision_for(fixture(), 'mms')
            self.assertEqual(revision.facts['permissions'][1], 'partial')
            self.assertEqual(revision.stalled_probes, ('permissions',))
            self.assertEqual(V.I.checks.next_check(fixture())['check'], 'permission_action')

    def test_no_unanswered_removes_reopening_of_an_unanswered_question(self):
        history = V.B.recorded_public_prefix()
        with V.active('full'):
            full = V.I.checks.next_check(history)
        with V.active('no_unanswered_followup'):
            removed = V.I.checks.next_check(history)
        self.assertEqual(full['check'], 'wifi_calling')
        self.assertIsNone(removed)

    def test_all_variants_restore_import_bindings(self):
        for name in V.FLAGS:
            with V.active(name):
                pass
            self.assertIs(V.I.planner.propose_probe, V.ORIGINAL_PROBE)
            self.assertIs(V.I.checks.next_check, V.ORIGINAL_CHECK)
            self.assertIs(V.I.planner.revision_for, V.I.ORIGINAL_REVISION)


if __name__ == '__main__':
    unittest.main()

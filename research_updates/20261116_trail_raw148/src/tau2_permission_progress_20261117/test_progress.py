"""A partial observation is retained while a redundant automatic read is blocked."""
import unittest
from progress import *
from adapter import PlannerExperience, PROFILE, checkpoint, unpack, ROOT
from v28_rsi.tau2_persistent_repair import PERMISSION_CHECK
sys.path.insert(0, str(CODE.parent / 'tau2_permission_action_identity_20261117'))
from guard import stopped_public_history


def message(role, text):
    return (I.N.messages.AssistantMessage if role == 'assistant' else I.N.messages.UserMessage)(role=role, content=text)


class ProgressTests(unittest.TestCase):
    def test_first_partial_observation_is_information_gain(self):
        history = [message('assistant', PERMISSION_CHECK), message('user', 'Storage: granted. SMS: unknown.')]
        receipt = progress_receipt(history)
        self.assertTrue(receipt['information_changed'])
        self.assertFalse(receipt['stalled'])

    def test_same_state_after_second_check_is_no_progress(self):
        history = [message('user', 'Storage: granted. SMS: unknown.'), message('assistant', PERMISSION_CHECK),
                   message('user', 'SMS permission is not listed. Storage permission is granted.')]
        receipt = progress_receipt(history)
        self.assertTrue(receipt['stalled'])
        self.assertEqual(receipt['current_states'], {'storage': 'granted', 'sms': 'unknown'})

    def test_new_partial_information_can_reopen_a_check(self):
        history = [message('user', 'SMS: unknown.'), message('assistant', PERMISSION_CHECK),
                   message('user', 'Storage: granted. SMS: unknown.')]
        self.assertTrue(progress_receipt(history)['information_changed'])
        self.assertFalse(progress_receipt(history)['stalled'])

    def test_blocked_or_cleared_state_is_not_suppressed(self):
        for state in ('denied', 'granted'):
            history = [message('user', 'Storage: granted. SMS: unknown.'), message('assistant', PERMISSION_CHECK),
                       message('user', 'SMS: ' + state + '.')]
            self.assertFalse(progress_receipt(history)['stalled'])

    def test_intention_is_not_a_new_observation(self):
        history = [message('user', 'Storage: granted. SMS: unknown.'), message('assistant', PERMISSION_CHECK),
                   message('user', 'I will grant SMS permission.')]
        receipt = progress_receipt(history)
        self.assertEqual(receipt['current_states']['sms'], 'unknown')
        self.assertEqual(receipt['observed_turn'], 0)

    def test_native_recorded_controller_changes_without_falsifying_facts(self):
        history = stopped_public_history()[:-1]
        path = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01/task_6d464a8d9c99158b/full_learning'
        stream = PlannerExperience(PROFILE)
        vars(stream).update(unpack(checkpoint(path)['before']['state']))
        with I.active(unanswered=True):
            old_revision = I.checks.revision_for(history, 'mms')
            old = I.planner.propose_probe(old_revision, stream)
            old_next = I.checks.next_check(history)
        with active():
            revision = I.checks.revision_for(history, 'mms')
            new = I.planner.propose_probe(revision, stream)
        self.assertEqual(old[0], 'permissions')
        self.assertEqual(old_next['check'], 'mms_retest')
        self.assertNotEqual(new[0], 'permissions')
        self.assertEqual(old_revision.facts, revision.facts)
        self.assertEqual(revision.facts['permissions'][1], 'partial')
        self.assertEqual(revision.stalled_probes, ('permissions',))

    def test_alias_is_recognized_as_the_same_permission_probe(self):
        for question in (PERMISSION_CHECK, I.planner.QUESTIONS['permissions']):
            history = [message('user', 'Storage: granted. SMS: unknown.'), message('assistant', question),
                       message('user', 'SMS: unknown. Storage: granted.')]
            self.assertTrue(progress_receipt(history)['stalled'])

    def test_restores_original_bindings(self):
        original = I.planner.propose_probe
        with active():
            self.assertIs(I.planner.propose_probe, propose_probe)
        self.assertIs(I.planner.propose_probe, original)


if __name__ == '__main__':
    unittest.main()

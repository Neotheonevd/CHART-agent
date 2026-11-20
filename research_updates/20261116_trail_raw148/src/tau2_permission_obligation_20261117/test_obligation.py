"""Public-history tests, including the newly sealed native regression."""
import unittest
import obligation as O
from adapter import ROOT, load, sha, visible_messages

RUN = ROOT / 'runs/tau2_progress_full114_live_20261117_01'


def fixture():
    report = load(RUN / 'OFFLINE_AUDIT.json')
    assert report['passed'] and report['summary_sha256'] == sha(RUN / 'SUMMARY.json')
    case = report['paired']['losses'][0]
    folder = RUN / case
    path = folder / 'LAST_TRAJECTORY.json'
    assert sha(path) == load(folder / 'CASE_FROZEN.json')['files']['LAST_TRAJECTORY.json']
    rows = load(path)['messages']
    cut = next(i for i, row in enumerate(rows) if row['role'] == 'assistant'
               and any(call['name'] == 'transfer_to_human_agents' for call in row.get('tool_calls') or []))
    classes = {'assistant': O.P.I.N.messages.AssistantMessage, 'user': O.P.I.N.messages.UserMessage,
               'tool': O.P.I.N.messages.ToolMessage, 'system': O.P.I.N.messages.SystemMessage}
    return visible_messages([classes[row['role']].model_validate(row) for row in rows[:cut]])


def user(text):
    return O.P.I.N.messages.UserMessage(role='user', content=text)


def assistant(text):
    return O.P.I.N.messages.AssistantMessage(role='assistant', content=text)


class ObligationTests(unittest.TestCase):
    def test_recorded_failure_gets_one_targeted_action_and_preserves_unknown(self):
        history = fixture()
        with O.active():
            before = O.P.revision_for(history, 'mms')
            action = O.P.I.checks.next_check(history)
            after = O.P.revision_for(history, 'mms')
        self.assertEqual(action['check'], 'permission_action')
        self.assertEqual(action['permission'], 'sms')
        self.assertEqual(action['observation'], 'unknown')
        self.assertEqual(before.facts, after.facts)
        self.assertEqual(before.facts['permissions'][1], 'partial')

    def test_same_action_is_never_repeated(self):
        history = fixture() + [assistant(O.action_question('sms')), user('SMS permission is still not listed.')]
        with O.active():
            self.assertIsNone(O.next_check(history))

    def test_equivalent_prior_action_is_not_repeated(self):
        history = fixture() + [assistant('Please enable SMS permission for the messaging app.'),
                               user('SMS permission is not listed.')]
        with O.active():
            self.assertIsNone(O.next_check(history))

    def test_explicit_transfer_is_honored(self):
        history = fixture() + [user('Please transfer me to a human agent now.')]
        with O.active():
            self.assertIsNone(O.next_check(history))

    def test_refusal_and_unsupported_do_not_trigger_action(self):
        for text in ("I don't want to change app permissions.",
                     'SMS permission is not available on this app.',
                     'I cannot grant SMS permission.'):
            with self.subTest(text=text), O.active():
                self.assertIsNone(O.next_check(fixture() + [user(text)]))

    def test_granted_permission_is_not_requested(self):
        with O.active():
            action = O.next_check(fixture() + [user('SMS permission is granted. Storage permission is granted.')])
        self.assertTrue(action is None or action['check'] != 'permission_action')

    def test_intention_does_not_establish_grant(self):
        with O.active():
            history = fixture() + [user('I will enable SMS permission.')]
            revision = O.P.revision_for(history, 'mms')
            action = O.next_check(history)
        self.assertEqual(revision.permission_probe_progress['current_states']['sms'], 'unknown')
        self.assertEqual(action['permission'], 'sms')

    def test_success_does_not_trigger_action(self):
        with O.active():
            action = O.next_check(fixture() + [user('My messaging app can send MMS now. The test succeeded.')])
        self.assertTrue(action is None or action['check'] != 'permission_action')

    def test_original_bindings_are_restored(self):
        original = O.P.I.checks.next_check
        with O.active():
            self.assertIs(O.P.I.checks.next_check, O.next_check)
        self.assertIs(O.P.I.checks.next_check, original)


if __name__ == '__main__':
    unittest.main()

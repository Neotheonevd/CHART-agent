"""Fact and graph behavior under explicit, partial, negated and updated evidence."""
import unittest
from permissions import permission_evidence
from integration import *


class PermissionTests(unittest.TestCase):
    def test_joint_clear_requires_every_required_observation(self):
        self.assertEqual(permission_evidence([(3, 'SMS: granted; storage: granted.')]), (3, 'clear'))
        self.assertEqual(permission_evidence([(3, 'Storage permission is granted.')]), (3, 'partial'))
        self.assertIsNone(permission_evidence([(3, 'Phone permission is granted.')]))

    def test_possession_for_and_now_are_positive_receipts(self):
        for text in ('The messaging app has permission for SMS, storage, and phone.',
                     'It now shows the messaging app has permission for SMS, storage, and phone.',
                     'The messaging app now has SMS, storage, and phone permissions granted.'):
            with self.subTest(text=text):
                self.assertEqual(permission_evidence([(1, text)]), (1, 'clear'))

    def test_completed_report_survives_following_question(self):
        self.assertEqual(permission_evidence([(1, 'I granted storage permission. What should I do next?')]), (1, 'partial'))
        self.assertEqual(permission_evidence([(1, 'SMS: granted; storage: granted. Do you want me to test MMS?')]), (1, 'clear'))

    def test_possession_of_one_permission_does_not_satisfy_another(self):
        self.assertEqual(permission_evidence([(1, 'It has permission for storage and phone, but not for SMS.')]), (1, 'blocked'))
        self.assertEqual(permission_evidence([(1, 'It has permission for storage and phone. I don’t see anything about SMS permission—does that matter?')]), (1, 'partial'))

    def test_status_before_colon_and_quoted_names(self):
        self.assertEqual(permission_evidence([(1, 'Granted: sms, phone; Not granted: storage.')]), (1, 'blocked'))
        self.assertEqual(permission_evidence([(1, 'The app does not have “storage” or “sms” permissions.')]), (1, 'blocked'))

    def test_negative_capability_is_not_an_intention(self):
        self.assertEqual(permission_evidence([(1, "I can't see SMS permissions.")]), (1, 'partial'))
        self.assertIsNone(permission_evidence([(1, 'I can grant SMS permission.')]))

    def test_multiple_permissions_can_be_confirmed_together(self):
        for text in ('SMS and storage permissions are granted.', 'Both SMS and storage permissions: granted.',
                     'I granted SMS and storage permissions.', 'The app has SMS and storage permissions.',
                     'SMS and storage permissions are both granted.', 'SMS and storage permissions have been successfully granted.'):
            with self.subTest(text=text):
                self.assertEqual(permission_evidence([(3, text)]), (3, 'clear'))

    def test_unlisted_permission_is_unknown_not_denied_or_clear(self):
        text = 'The messaging app has storage and phone permissions granted. I don’t see SMS permission listed.'
        self.assertEqual(permission_evidence([(32, text)]), (32, 'partial'))
        self.assertEqual(report_facts(text)['permissions'], 'partial')

    def test_negation_and_different_permissions_are_not_shared(self):
        for text in ('Storage: granted; SMS: denied.', 'SMS permission is not granted. Storage permission is granted.',
                     'Storage permission is granted but SMS permission is missing.', 'The app does not have SMS permissions.'):
            with self.subTest(text=text):
                self.assertEqual(permission_evidence([(1, text)]), (1, 'blocked'))

    def test_questions_future_and_hypothetical_are_not_receipts(self):
        for text in ('Should I grant SMS and storage permissions?', 'I will grant SMS permission.',
                     'If SMS permission is granted, MMS might work.', 'I can check storage permissions.',
                     'SMS and storage permissions are granted?'):
            with self.subTest(text=text):
                self.assertIsNone(permission_evidence([(1, text)]))

    def test_ambiguous_mentions_cannot_clear(self):
        self.assertIsNone(permission_evidence([(1, 'I checked SMS and storage permissions.')]))
        self.assertEqual(permission_evidence([(1, 'SMS permission is not denied.')]), (1, 'partial'))

    def test_evidence_accumulates_across_reports_but_later_unknown_reopens(self):
        reports = [(1, 'SMS: granted.'), (4, 'Storage: granted.')]
        self.assertEqual(permission_evidence(reports), (4, 'clear'))
        self.assertEqual(permission_evidence(reports + [(9, 'I cannot see SMS permissions.')]), (9, 'partial'))
        self.assertEqual(permission_evidence(reports + [(9, 'SMS: denied.')]), (9, 'blocked'))

    def test_later_explicit_grant_clears_known_blocker(self):
        self.assertEqual(permission_evidence([(1, 'SMS: denied. Storage: granted.'), (4, 'I granted SMS permission.')]), (4, 'clear'))

    def test_revision_and_linked_graph_use_the_same_partial_evidence(self):
        history = [N.messages.UserMessage(role='user', content='I cannot send a picture message.'),
                   N.messages.AssistantMessage(role='assistant', content=planner.QUESTIONS['permissions']),
                   N.messages.UserMessage(role='user', content='Storage permission is granted. SMS permission is not listed.')]
        with active():
            revision = checks.revision_for(history, 'mms')
            graphs = checks.linked_graphs(revision, [(2, history[-1].content)])
        self.assertEqual(revision.facts['permissions'], (2, 'partial'))
        self.assertEqual(graphs['attribution']['permissions']['status'], 'partial')

    def test_revision_no_longer_counts_unobserved_name_as_granted(self):
        history = [N.messages.UserMessage(role='user', content='Storage permission is granted. SMS is unknown.'),
                   N.messages.UserMessage(role='user', content='Storage permission is still granted.')]
        self.assertEqual(revision_for(history, 'mms').facts['permissions'][1], 'partial')

    def test_other_fact_channels_unchanged(self):
        text = 'Wi-Fi Calling is on. Data roaming is off. I am at home. MMSC URL: https://example.invalid/mms'
        self.assertEqual(report_facts(text), ORIGINAL_FACTS(text))

    def test_patch_restores_original_bindings(self):
        with active():
            self.assertIs(checks.revision_for, revision_for)
            self.assertIs(planner.report_facts, report_facts)
        self.assertIs(checks.revision_for, ORIGINAL_REVISION)
        self.assertIs(planner.report_facts, ORIGINAL_FACTS)

    def test_combined_followup_uses_corrected_revision_and_restores(self):
        old = checks.next_check
        with active(unanswered=True):
            self.assertIs(checks.next_check.__globals__['revision_for'], revision_for)
            modules = [importlib.import_module(name) for name in ('v28_rsi.tau2_dialogue_recovery_actor',
                       'v28_rsi.tau2_directional_learning', 'v28_rsi.tau2_persistent_repair', 'v28_rsi.tau2_residual_graph_rsi')]
            self.assertTrue(all(module.next_check is checks.next_check for module in modules))
        self.assertIs(checks.next_check, old)


if __name__ == '__main__':
    unittest.main()

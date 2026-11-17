import importlib
import unittest
from bounded_followup import N, original, next_check, active, BINDINGS, recorded_public_prefix


class Tests(unittest.TestCase):
    def setUp(self):
        self.history = recorded_public_prefix()

    def with_user(self, text):
        return self.history + [N.messages.UserMessage(role='user', content=text)]

    def test_real_unanswered_multi_check_gets_one_focused_question(self):
        self.assertIsNone(original.next_check(self.history))
        result = next_check(self.history)
        self.assertEqual(result['check'], 'wifi_calling')
        self.assertEqual(result['question'], original.QUESTIONS['wifi_calling'])
        self.assertFalse(any(m.role == 'tool' and m.requestor == 'user' for m in self.history))

    def test_unknown_after_canonical_followup_does_not_loop(self):
        history = self.history + [N.messages.AssistantMessage(role='assistant', content=original.QUESTIONS['wifi_calling']),
                                  N.messages.UserMessage(role='user', content='I do not know how to do that check.')]
        self.assertIsNone(next_check(history))

    def test_confirmed_off_is_not_queried_again(self):
        result = next_check(self.with_user('I checked the setting. Wi-Fi Calling is currently turned OFF.'))
        self.assertTrue(result is None or result['check'] != 'wifi_calling')

    def test_confirmed_on_is_a_known_blocker_not_an_unanswered_question(self):
        result = next_check(self.with_user('I checked the setting. Wi-Fi Calling is currently turned ON.'))
        self.assertTrue(result is None or result['check'] != 'wifi_calling')

    def test_explicit_human_request_is_respected(self):
        self.assertIsNone(next_check(self.with_user('Please transfer me to a human agent.')))

    def test_successful_goal_retest_does_not_reopen_diagnostics(self):
        self.assertIsNone(next_check(self.with_user('My messaging app can now send MMS messages.')))

    def test_wifi_radio_off_does_not_answer_wifi_calling(self):
        result = next_check(self.with_user('The Wi-Fi radio is OFF and I am not connected to Wi-Fi. MMS still cannot be sent.'))
        self.assertIsNotNone(result)
        self.assertEqual(result['check'], 'wifi_calling')

    def test_all_existing_bindings_change_only_within_candidate_scope(self):
        modules = [importlib.import_module(name) for name in BINDINGS]
        before = [module.next_check for module in modules]
        with active():
            self.assertTrue(all(module.next_check is next_check for module in modules))
        self.assertEqual([module.next_check for module in modules], before)


if __name__ == '__main__':
    unittest.main()

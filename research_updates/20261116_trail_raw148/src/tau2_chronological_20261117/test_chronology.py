"""Use real frozen feedback to guard against cross-arm state contamination."""
import unittest
from copy import deepcopy
import online_study as S


class ChronologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = S.load(S.BASE / 'COHORT.json')

    def test_observed_feedback_rebuilds_real_policy_change(self):
        stream = S.fresh_stream()
        changes = 0
        for row in self.rows[:12]:
            cp = S.checkpoint(S.BASE / row['case'] / 'full_learning')
            S.advance(stream, cp, row['index'], True)
            changes += cp['policy_changed']
        self.assertGreater(changes, 0)
        self.assertNotEqual(stream.policy_hash, S.fresh_stream().policy_hash)

    def test_frozen_arm_stays_empty_across_same_tasks(self):
        stream = S.fresh_stream()
        for row in self.rows[:12]:
            cp = S.checkpoint(S.BASE / row['case'] / 'frozen_learning')
            S.advance(stream, cp, row['index'], False)
        self.assertEqual(stream.policy_hash, S.fresh_stream().policy_hash)

    def test_later_foreign_checkpoint_is_rejected(self):
        cp = S.checkpoint(S.BASE / self.rows[11]['case'] / 'full_learning')
        with self.assertRaisesRegex(AssertionError, 'previous own after-state'):
            S.advance(S.fresh_stream(), cp, 11, True)

    def test_reward_or_edited_after_cannot_create_learning(self):
        cp = deepcopy(S.checkpoint(S.BASE / self.rows[0]['case'] / 'full_learning'))
        cp['after']['policy_hash'] = 'fabricated-policy'
        with self.assertRaisesRegex(AssertionError, 'reconstruction differs'):
            S.advance(S.fresh_stream(), cp, 0, True)

    def test_learning_checkpoint_cannot_be_imported_into_control(self):
        cp = S.checkpoint(S.BASE / self.rows[0]['case'] / 'full_learning')
        with self.assertRaises(AssertionError):
            S.advance(S.fresh_stream(), cp, 0, False)


if __name__ == '__main__':
    unittest.main()

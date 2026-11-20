"""Real native fixtures verify sequence replay and divergence detection offline."""
import unittest
import full_study as S


class NativeReplayBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.rows, _, _ = S.references()

    def test_unchanged_original_native_path(self):
        row = self.rows[0]
        folder = S.BASE / row['case'] / 'full_learning'
        result = S.replay_reference(folder, row)
        budget = S.logical_budget(folder, self.p)
        self.assertTrue(result['passed'])
        self.assertEqual(result['model_calls_replayed'], budget['calls'])

    def test_changed_parent_is_not_reused(self):
        row = self.rows[100]
        with self.assertRaises(S.A.ReplayMismatch):
            S.replay_reference(S.BASE / row['case'] / 'full_learning', row)

    def test_mixed_cached_and_live_sequence_exact(self):
        row = self.rows[100]
        folder = S.TARGET / row['case']
        result = S.replay_reference(folder, row)
        budget = S.logical_budget(folder, self.p)
        self.assertEqual(result['model_calls_replayed'], 45)
        self.assertEqual(budget['calls'], 45)
        self.assertEqual(budget['tokens'], 278578)
        self.assertEqual(result['experience'], S.checkpoint(folder))


if __name__ == '__main__':
    unittest.main()

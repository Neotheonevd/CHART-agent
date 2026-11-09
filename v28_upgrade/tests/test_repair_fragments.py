import unittest

from v28_rsi.repair_fragments import verified_fragment_tests


class FragmentTests(unittest.TestCase):
    def test_combination_preserves_observed_orders_without_repeating_shared_action(self):
        def trial(names, deficit):
            actions = [{'requestor': 'user', 'name': name, 'arguments': {}} for name in names]
            return {'proposal': {'changes': actions}, 'outcome': {'absolute_error': deficit, 'success': False,
                     'errors': [], 'interventions_executed': actions}}

        tests, witnesses = verified_fragment_tests(
            [trial(['toggle'], 2), trial(['toggle', 'set_a'], 1), trial(['toggle', 'set_b'], 1)], 3, 8)
        self.assertEqual(len(witnesses), 2)
        self.assertEqual({tuple(a['name'] for a in t['changes']) for t in tests},
                         {('toggle', 'set_a', 'set_b'), ('toggle', 'set_b', 'set_a')})

import copy
import unittest
from direct_adapter import decide_direct, eligible


class Tests(unittest.TestCase):
    def setUp(self):
        self.packet = {'candidate_steps': {'incumbent': 4, 'alternative': 1}}
        self.sources = {'i': {'step': 4, 'text': 'I verified the current price as 60 dollars.'},
                        'a': {'step': 1, 'text': 'The proposed price is 60 dollars.'},
                        'elsewhere': {'step': 8, 'text': 'The proposed price is 60 dollars.'}}
        self.raw = {'selected': 'alternative', 'incumbent_span': 'i',
                    'incumbent_quote': 'verified the current price',
                    'alternative_span': 'a', 'alternative_quote': 'proposed price is 60 dollars',
                    'reason': 'The cited actions identify the alternative as the decisive error.'}

    def decide(self, receipt=None):
        return decide_direct(self.raw, self.packet, receipt, self.sources, {'reason': 'Original hypothesis'})

    def test_explicit_alternative_keeps_source_bound_commit_path(self):
        raw = copy.deepcopy(self.raw)
        paths, status = self.decide({'direction': 'incumbent', 'handoff': {'status': 'preserved'}})
        self.assertEqual(status, 'switch_requested')
        self.assertEqual(paths['alternative']['chain'], ['a'])
        self.assertEqual(paths['incumbent_span'], 'i')
        self.assertEqual(self.raw, raw)

    def test_quote_only_at_another_step_cannot_substitute_for_candidate(self):
        self.sources['a']['text'] = 'The proposed price is 25 dollars.'
        self.raw['alternative_span'] = 'elsewhere'
        self.assertEqual(self.decide()[1], 'unbound_direct_choice')

    def test_original_exact_quote_recovery_binds_the_actual_candidate(self):
        self.raw['alternative_span'] = 'elsewhere'
        paths, status = self.decide()
        self.assertEqual(status, 'switch_requested')
        self.assertEqual(paths['alternative']['chain'], ['a'])

    def test_each_candidate_needs_its_own_exact_quote(self):
        self.raw['incumbent_quote'] = 'an invented action'
        self.assertEqual(self.decide()[1], 'unbound_direct_choice')

    def test_incumbent_and_unresolved_do_not_switch(self):
        for selection in ('incumbent', 'unresolved'):
            self.raw = {'selected': selection}
            self.assertEqual(self.decide(), ({}, 'direct_' + selection))

    def test_third_candidate_and_unstructured_choice_are_rejected(self):
        for selected in ('third', 1, ['alternative'], None):
            self.raw['selected'] = selected
            self.assertEqual(self.decide()[1], 'invalid_direct_choice')

    def test_candidate_direction_is_not_an_earliest_step_rule(self):
        self.packet['candidate_steps'] = {'incumbent': 1, 'alternative': 4}
        self.raw.update(incumbent_span='a', incumbent_quote='proposed price is 60 dollars',
                        alternative_span='i', alternative_quote='verified the current price')
        self.assertEqual(self.decide()[1], 'switch_requested')
        self.packet['candidate_steps']['alternative'] = 1
        self.assertFalse(eligible(self.packet))


if __name__ == '__main__':
    unittest.main()

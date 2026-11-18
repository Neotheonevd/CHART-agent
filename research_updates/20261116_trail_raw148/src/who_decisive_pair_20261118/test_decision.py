"""Synthetic public traces exercise attribution behavior rather than model quality."""
import copy
import unittest

import decision


TASK = 'Select entries after June. Use the verified rate from the ledger.'
SOURCE = {
    's0': {'step': 0, 'text': 'The ledger supplied rate 2.', 'speaker': 'Clerk'},
    's1': {'step': 1, 'text': 'I discarded July and kept only May.', 'speaker': 'Filter'},
    's2': {'step': 2, 'text': 'I copied the May list unchanged. I then replaced the rate with 5.', 'speaker': 'Calculator'},
    's3': {'step': 3, 'text': 'Using the May list and rate 5, the answer is 20.', 'speaker': 'Reporter'},
}
PAIR = {'A': 1, 'B': 2}


def claim(side, kind):
    action = ['s1','discarded July'] if side == 'A' else ['s2','replaced the rate with 5']
    other = {'relay': ['s1','kept only May'], 'superseded':['s2','replaced the rate with 5'],
             'joint':['s2','replaced the rate with 5'] if side=='A' else ['s1','discarded July']}.get(kind)
    return {'effect':kind,'repair':'Correct the cited choice at its source.',
            'action':action,'requirement':['task','Select entries after June'],
            'use':['s3','Using the May list'],'outcome':['s3','the answer is 20'],'other':other}


class PairTests(unittest.TestCase):
    def winner(self, claims, pair=PAIR):
        graph = decision.verify_reader(claims,pair,TASK,SOURCE,{'s1','s2'},{'s3'})
        verdict = {side:{'effect':g['effect'],'action':g['action'],'outcome':g['outcome'],
                         'reason':'The cited choice controls the reported result.'}
                   for side,g in graph.items() if g is not None}
        return decision.adjudicate(verdict,graph,pair,SOURCE)

    def test_relay_points_to_upstream_origin(self):
        chosen = self.winner({'A':claim('A','sufficient'),'B':claim('B','relay')})
        self.assertEqual(chosen['step'],1)

    def test_reselection_can_move_responsibility_later(self):
        chosen = self.winner({'A':claim('A','superseded'),'B':claim('B','sufficient')})
        self.assertEqual(chosen['step'],2)

    def test_joint_blocker_forbids_single_credit_even_with_conflicting_other_side(self):
        for effect in ('sufficient','joint'):
            self.assertIsNone(self.winner({'A':claim('A',effect),'B':claim('B','joint')})['step'])

    def test_two_independently_sufficient_repairs_choose_earlier_under_slot_permutation(self):
        claims = {'A':claim('A','sufficient'),'B':claim('B','sufficient')}
        self.assertEqual(self.winner(claims)['step'],1)
        self.assertEqual(self.winner({'B':claims['A'],'A':claims['B']},{'B':1,'A':2})['step'],1)

    def test_unrelated_early_input_lacks_a_path_to_the_observed_outcome(self):
        item=claim('A','sufficient')
        item['use']=['s0','supplied rate']
        self.assertEqual(self.winner({'A':item,'B':claim('B','sufficient')})['step'],2)

    def test_unobserved_repair_does_not_create_evidence(self):
        item=claim('A','sufficient')
        item['outcome']=['s3','would have produced the correct result']
        self.assertIsNone(self.winner({'A':item})['step'])

    def test_wrong_step_or_postdecision_requirement_cannot_support_a_repair(self):
        for role,cite in [('action',['s2','copied the May']),('requirement',['s3','the answer is 20'])]:
            with self.subTest(role=role):
                item=claim('A','sufficient');item[role]=cite
                self.assertIsNone(self.winner({'A':item})['step'])

    def test_judge_cannot_bypass_a_missing_reader_or_change_source_address(self):
        graph=decision.verify_reader({'A':claim('A','sufficient')},PAIR,TASK,SOURCE,{'s1'},{'s3'})
        raw=copy.deepcopy(claim('A','sufficient'));raw['reason']='The final answer consumed this list.'
        for role,cite in [('action',['s2','copied the May']),('outcome',['s1','discarded July'])]:
            self.assertIsNone(decision.adjudicate({'A':{**raw,role:cite}},graph,PAIR,SOURCE)['step'])
        self.assertIsNone(decision.adjudicate({'B':raw},{'A':None,'B':None},PAIR,SOURCE)['step'])

    def test_malformed_fields_cannot_crash_or_create_a_vote(self):
        for key,bad in [('effect',[]),('action',[{},'discarded July']),('use','s3'),('repair',None)]:
            item=claim('A','sufficient');item[key]=bad
            self.assertIsNone(self.winner({'A':item})['step'])

    def test_reader_must_use_a_directed_source_and_a_terminal_observation(self):
        item=claim('A','sufficient')
        self.assertIsNone(decision.verify_reader({'A':item},PAIR,TASK,SOURCE,{'s0'},{'s3'})['A'])
        self.assertIsNone(decision.verify_reader({'A':item},PAIR,TASK,SOURCE,{'s1'},{'s2'})['A'])

import copy
import unittest
import policy as P


class RoutingTests(unittest.TestCase):
    def test_same_exploration_controls_then_only_learned_policy_consumes_feedback(self):
        state=P.initial(); cell='missing_original_step'
        for route,verified,handoff in [(P.COMPACT,False,False),(P.EXPANDED,True,True)]*2:
            for arm in ('learned','learning_removed'):
                self.assertEqual(P.choose_route(arm,cell,state,training=True),route)
            P.observe(state,cell,route,verified,handoff)
        before=copy.deepcopy(state)
        self.assertEqual(P.choose_route('learned',cell,state),P.EXPANDED)
        self.assertEqual(P.choose_route('learning_removed',cell,state),P.COMPACT)
        self.assertEqual(P.choose_route('learned','all_represented',state),P.COMPACT)
        self.assertEqual(state,before)

    def test_no_credit_from_unverified_handoff_or_a_tie(self):
        state=P.initial(); cell='all_represented'
        with self.assertRaises(ValueError):
            P.observe(state,cell,P.COMPACT,False,True)
        for _ in range(2):
            for route in (P.COMPACT,P.EXPANDED):
                P.observe(state,cell,route,True,False)
        self.assertEqual(P.choose_route('learned',cell,state),P.COMPACT)

    def test_split_ignores_input_order_and_keeps_cases_disjoint(self):
        rows=[{'case':f'{group}-{i}','group':group} for group in ('x','y') for i in range(30)]
        train,test=P.split(rows)
        self.assertEqual((train,test),P.split(list(reversed(rows))))
        self.assertEqual(len(train),48)
        self.assertFalse({r['case'] for r in train}&{r['case'] for r in test})

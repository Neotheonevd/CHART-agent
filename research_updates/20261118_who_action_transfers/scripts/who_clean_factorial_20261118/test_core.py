import unittest
import core_trial as trial


class CleanFactorial(unittest.TestCase):
    def test_whole_task_excluded_from_training(self):
        rows=[dict(case=c,phase=phase,group=g) for c,phase,g in
              [('a','calibration','A'),('b','calibration','B'),('c','evaluation','A'),('d','calibration','B')]]
        pubs={c:dict(question=q,reference_task_answer='42') for c,q in [('a','one'),('b','two'),('c','two'),('d','three')]}
        groups=trial.sets(rows,pubs)
        self.assertEqual(groups['clean'],['a','d'])
        self.assertEqual(len(groups['matched_count']),2)

    def test_eight_distinct_contracts_and_unmodified_warmup(self):
        states={'clean':{}}
        modes=[trial.options(arm,'evaluation',states) for arm in trial.BITS]
        fields=('competition','routing','admission')
        self.assertEqual(len({tuple(v[k] for k in fields) for v in modes}),8)
        self.assertTrue(all(trial.options(arm,'calibration',{})=={} for arm in trial.ARMS))

    def test_relaxed_rule_demands_three_votes(self):
        incumbent=dict(step=1,agent='A');candidate=dict(step=2,agent='B')
        def row(witness):
            return dict(context='terminal',witness=witness,incumbent=incumbent,candidate=candidate,
                        head_decisions=dict(facts=incumbent,direct=candidate))
        self.assertFalse(trial.relaxed([row(incumbent)])['terminal']['hold_switch'])
        state=trial.relaxed([row(incumbent),row(incumbent),row(candidate)])['terminal']
        self.assertTrue(state['hold_switch'])
        self.assertEqual(state['head'],'facts')


if __name__=='__main__':
    unittest.main()

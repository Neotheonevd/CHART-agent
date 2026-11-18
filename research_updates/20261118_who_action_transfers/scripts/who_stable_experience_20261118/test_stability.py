from collections import Counter
from itertools import combinations
import unittest
from stable_trial import memory


def row(k,oppose=True):
    first=dict(agent='A',step=0);second=dict(agent='B',step=2)
    return dict(case=k,context='terminal',incumbent=first,candidate=second,
                witness=first if oppose else second,head_decisions={'facts':first,'direct':second})


class Stability(unittest.TestCase):
    def test_corroboration_counts_distinct_questions(self):
        examples=[row(str(i)) for i in range(3)]
        separate={str(i):str(i) for i in range(3)}
        duplicated={'0':'x','1':'x','2':'y'}
        self.assertEqual(memory.fit(examples,separate)['terminal']['head'],'facts')
        self.assertEqual(memory.fit(examples,duplicated)['terminal']['head'],'direct')
        self.assertTrue(memory.fit(examples,duplicated,'native')['terminal']['hold_switch'])

    def test_exact_multiplicities_match_exhaustive_training(self):
        a,b='Algorithm-Generated','Hand-Crafted'
        info={'0':('same',a),'1':('same',b),'2':('two',a),'3':('three',b),'4':('four',b)}
        examples=[row(k,k!='2') for k in info]
        task={k:f for k,(f,g) in info.items()}
        for grouped in (False,True):
            dist=memory.exact_distribution(examples,info,1,2,grouped)
            for rule in memory.RULES:
                expected=Counter()
                for grp in combinations(examples,3):
                    ids={r['case'] for r in grp}
                    if sum(info[k][1]==a for k in ids)!=1 or grouped and (('0' in ids)!=('1' in ids)):
                        continue
                    state=memory.fit(grp,task,rule)
                    key=''.join(str(int(v)) for g in memory.CONTEXTS for v in (
                        state[g]['head']!=memory.native.default_head(g),state[g]['hold_switch']))
                    expected[key]+=1
                self.assertEqual(dict(expected),dist[rule])


if __name__=='__main__':
    unittest.main()

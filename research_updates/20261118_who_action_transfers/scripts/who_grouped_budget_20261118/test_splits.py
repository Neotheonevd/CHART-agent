from itertools import combinations
import unittest
import splits


def example():
    a,b=splits.GROUPS
    return [dict(case=str(i),group=g,phase=phase,family=f) for i,(g,phase,f) in enumerate([
        (a,'calibration','x'),(b,'evaluation','x'),(b,'calibration','y'),(a,'evaluation','z'),
        (a,'evaluation','w'),(b,'evaluation','p')])]


class WholeQuestionSplits(unittest.TestCase):
    def test_minimum_relative_to_all_feasible_assignments(self):
        rows=example()
        actual=splits.grouped(rows,'closest')
        distance=sum(actual[r['case']]!=r['phase'] for r in rows)
        costs=[]
        all_families=sorted({r['family'] for r in rows})
        for n in range(len(all_families)+1):
            for subset in combinations(all_families,n):
                cal=[r for r in rows if r['family'] in subset]
                if len(cal)==2 and len({r['group'] for r in cal})==2:
                    costs.append(sum((r['family'] in subset)!=(r['phase']=='calibration') for r in rows))
        self.assertEqual(distance,min(costs))

    def test_independent_salts_preserve_targets_and_do_not_read_labels(self):
        rows=example()
        for design in ('closest','hash_a','hash_b'):
            a=splits.grouped(rows,design)
            self.assertEqual(a,splits.grouped([dict(r,private_unused=True) for r in reversed(rows)],design))
            self.assertEqual(a['0'],a['1'])
            self.assertEqual(sum(v=='calibration' for v in a.values()),2)


if __name__=='__main__':
    unittest.main()

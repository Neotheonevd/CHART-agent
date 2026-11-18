import unittest

import challenge as c


class RuleTests(unittest.TestCase):
    def test_roles_and_external_vote_do_not_entitle_each_other(self):
        pairs=[dict(origin=1,reporter=4)];base=dict(step=2,agent='B')
        for index,expected in [(1,'origin_only'),(4,'reporter_only'),(6,'external')]:
            vote=dict(coord=dict(step=index,agent='X'),action={'step':index})
            adopted={m for m in c.rule.MODES if c.rule.decide(base,pairs,vote,m)!=base}
            self.assertIn(expected,adopted)
            self.assertEqual('full' in adopted,index in (1,4))
            self.assertNotIn('retain',adopted)
            vote['action']=None
            self.assertEqual(c.rule.decide(base,pairs,vote),base)

    def test_view_explores_both_before_replacing_the_prior(self):
        exp=c.rule.Experience();costs={'indexed':1400,'original':1400}
        seen=[]
        for _ in range(8):
            name=exp.choose('dispute',costs,True);seen.append(name)
            exp.observe('dispute',name,name=='original',{'tokens':500,'reserve':1400})
        self.assertEqual(set(seen[:2]),set(costs))
        self.assertEqual(seen[-1],'original')
        self.assertEqual(exp.choose('dispute',{'indexed':1400},False),'indexed')

    def test_native_hold_preserves_already_paid_requests(self):
        class Clock:
            count=3;used=70
            def inspect(self,cid,n,req):
                return 'cached' if n==0 else 'new'
        class Req: reserve=50
        reserve=c.NativeAllowance(Clock(),4,110)
        self.assertEqual(reserve.inspect('x',1,Req()),'token_cap')
        self.assertEqual(reserve.inspect('x',0,Req()),'cached')


if __name__=='__main__':
    unittest.main()

import unittest
import family_run as run

p=run.policy


def trace(events,question='Which record did the panel approve?',reference='B'):
    public=dict(question=question,reference_task_answer=reference,history=[dict(name=n,content=t) for n,t in events])
    return p.Trace(public,run.a.b.registry(public))


class TaskFamilyTest(unittest.TestCase):
    def test_exact_identity_preserves_operator_and_reference(self):
        def key(q,a):
            return p.family(dict(question=q,reference_task_answer=a))
        self.assertNotEqual(key('3-2','1'),key('3+2','1'))
        self.assertNotEqual(key('3-2','1'),key('3-2','5'))

    def test_task_only_overlap_cannot_nominate(self):
        a=trace([('Archivist','Saffron Monolith dossier.')],question='Saffron Monolith dossier')
        b=trace([('Auditor','Saffron Monolith dossier.')],question='Saffron Monolith dossier')
        self.assertFalse(p.align(a,b,b.units[0]))
        self.assertTrue(p.align(a,b,b.units[0],mask=False))

    def test_independent_cues_and_registered_span(self):
        a=trace([('Archivist','I searched the cobalt ledger for spindle QX73.'),('Writer','I verified the damaged amber manuscript.')])
        b=trace([('Explorer','I searched the discarded cobalt ledger for spindle QX73.')])
        twin=p.align(a,b,b.units[0])
        own=p.local(a,dict(agent='Archivist',step=0,reason='The archivist searched the cobalt spindle QX73 ledger.'))
        self.assertTrue(p.accept(twin,own,'strict'))
        self.assertFalse(p.accept(twin,[],'strict'))
        record=p.public_choices(a,b,twin)[0]
        self.assertEqual(record['decision'],dict(step=0,agent='Archivist'))
        self.assertEqual(record['donor']['sha256'],p.digest(b.history[0]['content']))

    def test_identical_target_rivals_prevent_switch(self):
        line='I searched the cobalt ledger for spindle QX73.'
        t=trace([('Archivist',line),('Writer',line)])
        donor=trace([('Other',line)])
        rows=p.align(t,donor,donor.units[0])
        self.assertFalse(p.distinctive(rows))
        self.assertTrue(p.accept(rows,[],'top'))

    def test_browser_page_is_not_agent_speech(self):
        t=trace([('WebSurfer','I clicked the column header.\nAddress: https://example.org\nThe cobalt ledger proved a conclusion.')])
        self.assertTrue(t.units[0])
        self.assertNotIn('cobalt',set().union(*(u.terms for u in t.units[0])))

    def test_frozen_and_chronological_donors_differ(self):
        t=trace([('Archivist','A cobalt ledger was preserved.')])
        prior=run.Prior('prev','Hand-Crafted','evaluation',0,t,None,[])
        self.assertEqual(run.previous([prior],t,'Algorithm-Generated','evaluation')[:2],(prior,None))
        prior.phase='calibration'
        self.assertEqual(run.previous([prior],t,'Algorithm-Generated','evaluation')[:2],(prior,prior))
        self.assertEqual(run.previous([prior],t,'Hand-Crafted','evaluation')[:2],(None,None))


if __name__=='__main__':
    unittest.main()

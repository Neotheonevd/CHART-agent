import unittest

import retrospective as study


def case(events,question='Locate the faulty decision.'):
    public=dict(question=question,reference_task_answer='Reviewed specimen.',history=[dict(name=n,content=v) for n,v in events])
    cards=study.a.b.registry(public)
    return public,cards


class SourceTests(unittest.TestCase):
    def test_retracted_value_persisted_or_repaired(self):
        base=[('Analyst','I put GX774 in the field.'),('Reviewer','Replace `GX774` with `GX815`.')]
        for value,expected,accepted in [('GX774','source_reused',True),('GX815','replacement_used',False)]:
            p,c=case(base+[('Editor','The filed record gives '+value+'.')])
            edges=study.policy.sources(p,c,{})
            self.assertEqual([e['continuation'] for e in edges],[expected])
            study.check_citations(p,edges)
            got=study.policy.compete(edges,c,dict(agent='Editor',step=2))
            self.assertEqual(got['status']=='admitted',accepted)
            if accepted:
                self.assertEqual(got['decision'],dict(agent='Analyst',step=0))
                self.assertEqual(study.policy.compete(edges,c,None,'feedback_owner')['decision'],dict(agent='Reviewer',step=1))

    def test_same_task_mention_is_insufficient(self):
        p,c=case([('Analyst','My reading is GX774.'),('Editor','GX774 is incorrect.')],question='Find GX774.')
        self.assertEqual(study.policy.sources(p,c,{}),[])

    def test_first_person_cannot_blame_another_speaker(self):
        p,c=case([('A','My rows use AX991.'),('B','I used AX991.'),('B','I was wrong about AX991.')])
        edges=study.policy.sources(p,c,{'reason':'AX991 was copied.'})
        self.assertEqual([e['origin']['step'] for e in edges],[1])

    def test_tied_origins_do_not_authorize_override(self):
        p,c=case([('A','Our entry is KK773.'),('B','Our entry is KK773.'),('Reader','KK773 is incorrect.'),('End','KK773 was submitted.')])
        edges=study.policy.sources(p,c,{})
        out=study.policy.compete(edges,c,dict(agent='End',step=3))
        self.assertEqual(out['status'],'retained')
        self.assertEqual({x['step'] for x in out['nominees']},{0,1})

    def test_malformed_ledger_and_runtime_log_are_not_challenges(self):
        p,c=case([('A','The selected registry is MAP456.'),('Orchestrator (thought)','Updated Ledger: []'),
                  ('WebSurfer','UserWarning: Model mapping may be incorrect for MAP456.'),
                  ('Computer_terminal','MAP456 is incorrect.')])
        self.assertEqual(study.policy.sources(p,c,{}),[])

    def test_new_source_must_precede_feedback(self):
        p,c=case([('A','ZA111 is incorrect.'),('B','We used ZA111.')])
        self.assertEqual(study.policy.sources(p,c,{}),[])


if __name__=='__main__':
    unittest.main()

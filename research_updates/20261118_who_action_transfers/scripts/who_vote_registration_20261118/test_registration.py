import unittest

import registration as r


class RegistrationTests(unittest.TestCase):
    def test_attributed_words_distinguish_each_candidate(self):
        public=dict(question='Which entry was submitted?',reference_task_answer='verified',history=[
            dict(name='A',content='I loaded the coastal census export.'),dict(name='B',content='I selected GX813 and the steelhopper exhibit.'),
            dict(name='A',content='The coastal census export has been sent.')])
        cards=r.a.b.registry(public);pair=[dict(origin=1,reporter=2)]
        claim='Agent Name: B\nStep Number: 1\nReason for Mistake: The agent selected GX813 and the steelhopper exhibit before approval.'
        raw=dict(predicted_agent='B',predicted_step='1');base=dict(agent='A',step=0)
        out,e=r.rule.review(public,cards,claim,raw,base,pair,None,base)
        self.assertEqual(out['contrastive'],dict(agent='B',step=1));self.assertTrue(e['distinguished'])
        public['history'][0]['content']=public['history'][1]['content']
        out,e=r.rule.review(public,cards,claim,raw,base,pair,None,base)
        self.assertEqual(out['contrastive'],base);self.assertFalse(e['distinguished'])

    def test_external_vote_does_not_change_local_decision(self):
        public=dict(question='Which entry?',reference_task_answer='answer',history=[dict(name='A',content='Initial coastal census.'),
            dict(name='B',content='I selected GX813 and the steelhopper exhibit.'),dict(name='C',content='I submitted the final spreadsheet.')])
        raw=dict(predicted_agent='B',predicted_step='1');base=dict(agent='A',step=0)
        text='The agent selected GX813 and the steelhopper exhibit before approval.'
        out,e=r.rule.review(public,r.a.b.registry(public),text,raw,base,[dict(origin=0,reporter=2)],None,base)
        self.assertEqual(out['contrastive'],base);self.assertEqual(out['external']['step'],1)

    def test_explicit_conflicting_coordinate_rebinds_to_quoted_source(self):
        public=dict(question='Find the registry.',reference_task_answer='Verified.',history=[
            dict(name='A',content='I submitted the map.'),dict(name='B',content='I consulted the other ledger.'),
            dict(name='B',content='The mismatched table was named harbor_GX813.csv and records the steelhopper exhibit.')])
        cards=r.a.b.registry(public);base=dict(agent='A',step=0)
        raw=dict(predicted_agent='B',predicted_step='0')
        text='B used the wrong file `harbor_GX813.csv` that records the steelhopper exhibit.'
        out,e=r.rule.review(public,cards,text,raw,base,[dict(origin=2,reporter=1)],None,base)
        self.assertEqual(out['contrastive'],dict(agent='B',step=2));self.assertNotEqual(e['kind'],'exact_coordinate')
        self.assertEqual(out['without_rebinding'],base);self.assertEqual(out['adjacent_only'],base)


if __name__=='__main__':unittest.main()

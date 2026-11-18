import unittest

import rejected_trial as r


def scenario(lines,reference='unresolved'):
    public=dict(question='Identify the disputed entry.',reference_task_answer=reference,
        history=[dict(name=actor,content=msg) for actor,msg in lines])
    base=dict(agent=lines[-1][0],step=len(lines)-1)
    return r.one(public,base,None)


class Rejections(unittest.TestCase):
    def test_earlier_material_assertion_can_be_rejected_at_terminal(self):
        v,edges=scenario([('A','The instrument was installed on 3 March 2011.'),('B','That contradicts the earlier claimed date of 2011-03-03.')])
        self.assertEqual(v['terminal_rejection']['decision'],dict(agent='A',step=0))
        self.assertEqual(v['reporter']['decision'],dict(agent='B',step=1));self.assertEqual(edges[0]['value_kind'],'date')

    def test_question_is_not_an_authored_assertion(self):
        v,_=scenario([('A','Was it 3 March 2011?'),('B','The previous claim of 2011-03-03 is incorrect.')])
        self.assertFalse(v['terminal_rejection']['used']);self.assertTrue(v['without_source_assertion']['used'])

    def test_multiple_independent_publishers_abstain(self):
        v,_=scenario([('A','It was GX799.'),('C','The value is GX799.'),('R','The earlier reported GX799 value is incorrect.')])
        self.assertFalse(v['terminal_rejection']['used']);self.assertEqual(v['first_origin']['decision']['step'],0)

    def test_manifest_repair_to_reference(self):
        for ending in ['Our earlier claim of GX799 was incorrect; the correct identifier is TT865.',
                       'Our earlier claim of GX799 was incorrect. Final answer: TT865.']:
            v,edges=scenario([('A','The identifier was GX799.'),('B',ending)],'TT865')
            self.assertTrue(edges[0]['reference_repaired']);self.assertFalse(v['terminal_rejection']['used'])
            self.assertTrue(v['without_repair_check']['used'])

    def test_nonterminal_or_hypothetical_critique(self):
        v,_=scenario([('A','The value was GX779.'),('B','The earlier claimed GX779 value is incorrect.'),('C','We submitted another proposal.')])
        self.assertFalse(v['terminal_rejection']['used']);self.assertTrue(v['without_terminal']['used'])
        h,e=scenario([('A','It was GX779.'),('B','The previous GX779 claim might be incorrect.')]);self.assertEqual(e,[])


if __name__=='__main__':unittest.main()

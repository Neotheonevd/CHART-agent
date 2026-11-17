import unittest
from bound_source_candidate import *


class BoundSourceContract(unittest.TestCase):
    def setUp(self):
        self.reads={'q0':dict(id='q0',span='a',paired_with='q1'),'q1':dict(id='q1',span='b',paired_with='q0'),'q2':dict(id='q2',span='c')}
        self.edit=dict(op='add',category='Formatting Errors',evidence_handle='q1',reason='independently violated format')
    def test_selected_source_and_peer_are_bound_together(self):
        actual=bind_final(dict(edits=[self.edit]),self.reads)['edits']
        self.assertEqual(actual,[dict(self.edit,location='b',relation_witness='q0')])
    def test_unknown_handle_or_nonreciprocal_pair_cannot_form_edit(self):
        self.assertEqual(bind_final(dict(edits=[dict(self.edit,evidence_handle='invented')]),self.reads)['edits'],[])
        self.reads['q0']['paired_with']='q2'
        self.assertEqual(bind_final(dict(edits=[self.edit]),self.reads)['edits'],[])
    def test_legacy_conflicting_address_is_rejected_not_repaired(self):
        for extra in (dict(location='a'),dict(relation_witness='q2')):
            self.assertEqual(bind_final(dict(edits=[dict(self.edit,**extra)]),self.reads)['edits'],[])
    def test_local_source_does_not_gain_fake_pair_and_category_not_invented(self):
        edit=dict(self.edit,evidence_handle='q2',category='unsupported label')
        bound=bind_final(dict(edits=[edit]),self.reads)['edits'][0]
        self.assertEqual(bound['location'],'c');self.assertNotIn('relation_witness',bound)
        rt=build_bound();_,accepted=rt.update_draft([],dict(edits=[bound]),self.reads,additions_only=True)
        self.assertEqual(accepted,[])
    def test_full_runtime_only_replaces_final_contract(self):
        # Existing branch fixture runs the real case function and Reader. Compare
        # identical artificial outputs, so only the intended full-final prompt changes.
        import test_pair_schema as fixture
        harness=fixture.RelationSchemaBoundary();original=fixture.build_fixed
        try:
            old,_,_=harness.run_variant(True)
            fixture.build_fixed=build_bound
            new,_,_=harness.run_variant(True)
        finally:fixture.build_fixed=original
        self.assertEqual(len(old),len(new))
        for a,b in zip(old,new):
            self.assertEqual(a[:2],b[:2])
            if a[:2]==('full',2):
                self.assertNotEqual(a[2]['messages'][0],b[2]['messages'][0])
                self.assertEqual(a[2]['messages'][1],b[2]['messages'][1])
            else:self.assertEqual(a,b)


if __name__=='__main__':unittest.main()

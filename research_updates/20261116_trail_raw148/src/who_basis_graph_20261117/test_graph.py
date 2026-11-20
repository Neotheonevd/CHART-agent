import copy
import unittest
from basis_graph import compile_graph,enrich

class Tests(unittest.TestCase):
    def setUp(self):
        self.pair={'incumbent':1,'alternative':3}
        self.sources={'p':{'step':1,'text':'Only use listed shops. Repeat the procedure.'},
                      'c':{'step':3,'text':'Repeat the procedure. Select from live records. Replace the shortlist.'},
                      'u':{'step':4,'text':'The calculation uses the selected live record.'}}
        self.receipt={'consumer':'u','direction':'alternative','handoff':{'status':'neutral_proposal'}}
        self.graph={'prior':{'kind':'binding_constraint','span':'p','quote':'Only use listed shops.'},
            'choice':{'kind':'reexecute','span':'c','quote':'Repeat the procedure.'},
            'use':{'span':'u','quote':'uses the selected live record'},'constraint_path':'retained','difference':None,
            'finding':'The prior constraint remains in the observed path.'}
    def compile(self):return compile_graph(self.graph,self.pair,self.receipt,self.sources,{'c':self.sources['c']})
    def test_retained_constraint_survives_later_execution(self):
        self.assertEqual(self.compile()['handoff'],'preserved')
    def test_binding_rule_cannot_claim_neutral_options(self):
        self.graph['constraint_path']='not_binding';self.graph['choice']['kind']='new_selection'
        self.graph['difference']={'kind':'new_information','span':'c','quote':'Select from live records.'}
        self.assertEqual(self.compile()['reason'],'neutrality_contradicts_node_roles')
    def test_new_selection_requires_bound_change_and_use(self):
        self.graph['constraint_path']='removed';self.graph['choice']['kind']='new_selection'
        self.assertEqual(self.compile()['reason'],'change_not_witnessed')
        self.graph['difference']={'kind':'new_information','span':'c','quote':'Select from live records.'}
        self.assertEqual(self.compile()['handoff'],'reselected')
        self.graph['use']['quote']='unobserved result'
        self.assertEqual(self.compile()['reason'],'unbound_node')
    def test_repeated_string_alone_retains_uncertainty(self):
        self.graph['constraint_path']='unclear';self.graph['prior']['quote']='Repeat the procedure.'
        self.assertIsNone(self.compile()['handoff'])
    def test_future_or_prior_change_cannot_displace(self):
        self.graph['constraint_path']='removed';self.graph['choice']['kind']='override'
        self.graph['difference']={'kind':'executed_override','span':'p','quote':'Only use listed shops.'}
        self.assertEqual(self.compile()['reason'],'unbound_change')
    def test_missing_graph_removes_unsubstantiated_handoff_without_mutation(self):
        old=copy.deepcopy(self.receipt)
        result=enrich(self.receipt,{},self.pair,{'p':self.sources['p'],'u':self.sources['u']},{'c':self.sources['c']})
        self.assertEqual(self.receipt,old);self.assertNotIn('handoff',result)
        self.assertEqual(result['basis_graph']['status'],'invalid')
    def test_derived_graph_is_consumed_by_original_responsibility_gate(self):
        from basis_adapter import flow
        raw={'alternative_status':'material','incumbent_status':'responsibility_displaced',
             'incumbent_claim':'Only use listed shops.','incumbent_span':'p','incumbent_quote':'Only use listed shops.',
             'alternative_span':'c','alternative_quote':'Repeat the procedure.',
             'use_span':'u','use_quote':'uses the selected live record','reason':'A later independently selected basis displaced the original.'}
        incumbent={'reason':'Only use listed shops.'}
        _,status=flow.decide_facts(raw,self.pair,self.receipt,self.sources,incumbent)
        self.assertEqual(status,'switch_requested')
        receipt=enrich(self.receipt,{'basis_graph':self.graph},self.pair,{'p':self.sources['p'],'u':self.sources['u']},{'c':self.sources['c']})
        _,status=flow.decide_facts(raw,self.pair,receipt,self.sources,incumbent)
        self.assertEqual(status,'incumbent_constraint_preserved')

if __name__=='__main__':unittest.main()

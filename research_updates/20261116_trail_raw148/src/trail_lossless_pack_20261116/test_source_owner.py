import unittest
from resolve_source_owner import resolve

class OwnershipGuards(unittest.TestCase):
    def fixture(self):
        return {'spans':[{'span_id':'step','span_name':'Step 1','span_attributes':{}},
            {'span_id':'model','span_name':'LiteLLMModel.__call__','parent_span_id':'step','span_attributes':{'output.value':'bad tool arguments'}},
            {'span_id':'tool','span_name':'VisitTool','parent_span_id':'step','span_attributes':{'output.value':'network failure'}}]}
    def test_decision_owner_and_external_failure_remain_distinct(self):
        pred={'errors':[{'category':'Formatting Errors','location':'step'}, {'category':'Service Errors','location':'step'},
                        {'category':'Formatting Errors','location':'tool'}]}
        result,changes=resolve(self.fixture(),pred)
        self.assertEqual([e['location'] for e in result['errors']],['model','step','tool'])
        self.assertEqual(pred['errors'][0]['location'],'step')
        self.assertEqual([e['category'] for e in result['errors']],[e['category'] for e in pred['errors']])
        self.assertEqual(len(changes),1)
    def test_multiple_model_children_abstain(self):
        trace=self.fixture();trace['spans'].append({'span_id':'other','span_name':'LiteLLMModel.__call__','parent_span_id':'step','span_attributes':{'output.value':'another action'}})
        pred={'errors':[{'category':'Formatting Errors','location':'step'}]}
        self.assertEqual(resolve(trace,pred),(pred,[]))
    def test_missing_output_or_parent_abstains(self):
        for mode in ('output','parent'):
            trace=self.fixture()
            if mode=='output':trace['spans'][1]['span_attributes']={}
            else:trace['spans'][1]['parent_span_id']='unrelated'
            pred={'errors':[{'category':'Formatting Errors','location':'step'}]}
            self.assertEqual(resolve(trace,pred),(pred,[]))

if __name__=='__main__':unittest.main()

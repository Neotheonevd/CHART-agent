import unittest
from source_owner import resolve,render_output


class EvidenceBoundaries(unittest.TestCase):
    def fixture(self,output='I deliberately call the undefined tool calculate_everything().'):
        quote='I deliberately call the undefined tool calculate_everything().'
        child=dict(span_id='m',span_name='LiteLLMModel.__call__',parent_span_id='s',span_attributes={'input.value':quote,'output.value':output})
        raw=dict(spans=[dict(span_id='s',span_name='Step 1',child_spans=[child])])
        events=[dict(span_id='s',content='Step result: '+quote),dict(span_id='m',content='input: '+quote+'\noutput: '+render_output(output))]
        pred=dict(errors=[dict(location='s',category='Tool-related',evidence=quote,description='An undefined tool was invented.')])
        return raw,events,pred
    def test_exact_own_output_moves_location_and_preserves_claim(self):
        raw,events,pred=self.fixture();result,changes,abstain=resolve(raw,events,pred)
        self.assertEqual(result['errors'][0]['location'],'m');self.assertEqual(pred['errors'][0]['location'],'s')
        self.assertEqual(result['errors'][0]['category'],pred['errors'][0]['category']);self.assertEqual(len(changes),1);self.assertEqual(abstain,[])
    def test_quote_in_input_only_does_not_establish_production(self):
        raw,events,pred=self.fixture('I will use the documented web search tool instead.')
        result,changes,abstain=resolve(raw,events,pred);self.assertEqual(result,pred);self.assertEqual(changes,[]);self.assertTrue(abstain)
    def test_external_service_error_is_not_assigned_to_model(self):
        raw,events,pred=self.fixture();pred['errors'][0]['category']='Service Errors'
        self.assertEqual(resolve(raw,events,pred)[0],pred)
    def test_multiple_producers_abstain(self):
        raw,events,pred=self.fixture();raw['spans'][0]['child_spans'].append(dict(span_id='m2',span_name='LiteLLMModel.__call__',parent_span_id='s'))
        self.assertEqual(resolve(raw,events,pred)[0],pred)
    def test_short_generic_output_does_not_justify_reassignment(self):
        raw,events,pred=self.fixture('ok');pred['errors'][0]['evidence']='ok';events[0]['content']='ok'
        self.assertEqual(resolve(raw,events,pred)[0],pred)


if __name__=='__main__':unittest.main()

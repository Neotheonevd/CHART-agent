import unittest
from v28_rsi.trail_native import compile_native_output,native_metrics,summarize_native,validate_native_output


class TrailNativeTests(unittest.TestCase):
    def test_compiler_dispatches_with_serialized_span_ids(self):
        public={'history':[{'content':'Visible original action'}]}
        expected={'category':'Tool-related','location':'span-a','evidence':'original action'}

        class Model:
            def generate(self,request):
                import json
                data=json.loads(request['messages'][1]['content'])
                assert data['public_spans'][0]['span_id']=='span-a'
                return {'errors':[expected]}

        self.assertEqual(compile_native_output(Model(),public,{'span_ids':{'0':'span-a'}},None)['errors'],[expected])

    def test_native_joint_is_multi_error_recall_with_fixed_denominator(self):
        label={'errors':[{'location':'a','category':'Tool-related'}, {'location':'b','category':'Goal Deviation'}]}
        pred={'errors':[{'location':'a','category':'Tool-related'}, {'location':'c','category':'Language-only'}]}
        first=native_metrics(label,pred)
        second=native_metrics({'errors':[label['errors'][0]]},None)
        self.assertEqual(first['location_category_joint'],0.5)
        self.assertEqual(first['pair_precision'],0.5)
        combined=summarize_native([first,second])
        self.assertEqual(combined['n'],2)
        self.assertEqual(combined['location_category_joint'],0.25)
        self.assertAlmostEqual(combined['weighted_category_f1'],4/9)

    def test_native_output_requires_actual_span_id_leaf_category_and_quote(self):
        events=[{'span_id':'a','content':'Actual source quote'}]
        valid={'category':'Tool-related','location':'a','evidence':'source quote'}
        raw={'errors':[valid,dict(valid,location='missing'),dict(valid,evidence='invented'),dict(valid,category='Hallucinations')]}
        result=validate_native_output(raw,events)
        self.assertEqual(result['errors'],[valid])
        self.assertEqual(result['invalid_error_records'],3)

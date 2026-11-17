import tempfile
import unittest
from study_bound import *


class ExecutionBoundaries(unittest.TestCase):
    def test_cache_miss_cannot_dispatch_extra_slots(self):
        manifest={'entries':{'cases/a/full/call_01':{'request_hash':'frozen'}}};body={'messages':[{'content':BOUND_ADD_ONLY}]}
        with self.assertRaises(ValueError):slot('cases/a/full/call_01','changed',manifest,{'a'},body)
        for rel in ('cases/b/full/call_02','cases/a/shared_local/call_02','cases/a/full/call_03'):
            with self.assertRaises(ValueError):slot(rel,'x',manifest,{'a'},body)
        self.assertEqual(slot('cases/a/full/call_02','x',manifest,{'a'},body),'new')
        with self.assertRaises(ValueError):slot('cases/a/full/call_02','x',manifest,{'a'},{'messages':[{'content':'old'}]})

    def test_real_case_function_binds_selected_paired_source_only_for_full(self):
        rt=build_bound()
        class Model:
            def __init__(self,gate,folder,**kwargs):self.folder=folder;self.calls=0;self.used_tokens=0;self.unknown_reserved_tokens=0
            def generate(self,request):
                index=self.calls;self.calls+=1;self.used_tokens+=10
                if self.folder.name=='shared_draft':return dict(errors=[])
                if self.folder.name!='full':return dict(additional_candidates=[]) if index==0 else dict(comparisons=[]) if index==1 else dict(edits=[])
                if index==0:return dict(additional_candidates=[],relations=[dict(from_span='a',to_span='b',type='independent',evidence_handles=['s0_all','s1_all'],reason='independent condition')])
                if index==1:return dict(comparisons=[dict(candidate_span='b',relation_id='e0',error_explanation='format broken',alternative_explanation='valid',decisive_observable='source format',queries=[dict(span=s,mode='head',needle='',purpose='test') for s in ('a','b')])])
                assert request['messages'][0]['content'].startswith(BOUND_ADD_ONLY)
                return dict(edits=[dict(op='add',category='Formatting Errors',evidence_handle='q1',reason='independently malformed output at selected source')])
        rt.case_run.__globals__['Model']=Model
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            out=Path(tmp).resolve();assert out.is_relative_to(ROOT/'runs')
            events=[dict(span_id=s,internal_step=i,name='model',content='Original source evidence '+s,structure=dict(parent=None,kind='LLM',links=[])) for i,s in enumerate(('a','b'))]
            save(out/'public.json',events)
            value=rt.case_run(out,dict(case='test',file='public.json'),SimpleNamespace(),{a:{} for a in rt.ARMS},preserve_local=True)
            self.assertIsNone(value['full']['error']);self.assertEqual(value['full']['logical_calls'],7)
            self.assertEqual(value['full']['prediction']['errors'][0]['location'],'b')
            self.assertEqual(value['full']['edits'][0]['relation_witness'],'q0')
            self.assertEqual(value['local_control']['prediction']['errors'],[])


if __name__=='__main__':unittest.main()

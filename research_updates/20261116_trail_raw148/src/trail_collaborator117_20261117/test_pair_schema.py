import tempfile
import unittest
from copy import deepcopy
from pair_schema_candidate import *


class RelationSchemaBoundary(unittest.TestCase):
    def run_variant(self,fixed):
        rt=build_fixed() if fixed else build();captured=[]
        class FakeModel:
            def __init__(self,gate,folder,calls=24,token_cap=600000):
                self.folder=folder;self.calls=0;self.used_tokens=0;self.unknown_reserved_tokens=0
            def generate(self,request):
                ordinal=self.calls;self.calls+=1;self.used_tokens+=10;captured.append((self.folder.name,ordinal,deepcopy(request)))
                system=request['messages'][0]['content'];payload=json.loads(request['messages'][1]['content'])
                if self.folder.name=='shared_draft':
                    return dict(errors=[dict(location='a',category='Formatting Errors',evidence_handle='s0_all',description='bad format')],scores=[])
                if ordinal==0:
                    relations=[dict(from_span='a',to_span='b',type='propagates',evidence_handles=['s0_all','s1_all'],reason='test source link')] if self.folder.name=='full' else []
                    return dict(additional_candidates=[],relations=relations)
                if ordinal==1:
                    if self.folder.name!='full':return dict(comparisons=[])
                    c=dict(candidate_span='a',error_explanation='bad format',alternative_explanation='valid call',decisive_observable='actual output',
                        queries=[dict(span=s,mode='head',needle='',purpose='read endpoint') for s in ('a','b')])
                    if NEW_SCHEMA in system:c['relation_id']='e0'
                    return dict(comparisons=[c])
                return dict(edits=[])
        rt.case_run.__globals__['Model']=FakeModel
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            out=Path(tmp).resolve();assert out.is_relative_to(ROOT/'runs')
            events=[dict(span_id=s,internal_step=i,name='model',content='Source evidence for endpoint '+s,structure=dict(parent=None,kind='LLM',links=[])) for i,s in enumerate(('a','b'))]
            save(out/'public.json',events)
            result=rt.case_run(out,dict(case='test',file='public.json'),SimpleNamespace(),{a:{} for a in rt.ARMS},preserve_local=True)
            process=load(out/'cases/test/full/PROCESS.json')
        return captured,result,process
    def test_schema_changes_full_comparison_only_and_connects_two_endpoints(self):
        original,result0,process0=self.run_variant(False);fixed,result1,process1=self.run_variant(True)
        self.assertEqual(len(original),10);self.assertEqual(len(fixed),10)
        for a,b in zip(original,fixed):
            self.assertEqual(a[:2],b[:2])
            if a[:2] not in [('full',1),('full',2)]:self.assertEqual(a[2],b[2])
        self.assertEqual(sum('paired_with' in r for r in process0['reads']),0)
        self.assertEqual(sum('paired_with' in r for r in process1['reads']),2)
        self.assertEqual(result0['full']['logical_calls'],7);self.assertEqual(result1['full']['logical_calls'],7)
        self.assertEqual(result0['local_control']['prediction'],result1['local_control']['prediction'])


if __name__=='__main__':unittest.main()

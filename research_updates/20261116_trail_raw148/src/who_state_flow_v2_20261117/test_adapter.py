import tempfile
import unittest
from adapter import *


class ReplyGate:
    def __init__(self,preserved=False):self.calls=0;self.preserved=preserved
    def generate(self,folder,request,output=2048):
        import json
        self.calls+=1
        payload=json.loads(request['messages'][1]['content'])
        if folder.name=='before':
            return dict(alternative_step=1,kind='independent',consumer_step=1,pivot=1,
                        search_term='source B',hypothesis='Analyst replaced the preliminary option with source B.')
        if folder.name=='judge':
            groups=payload['read_groups']; sources={**payload['common_sources'],**next(iter(groups.values()))}
            def at(step):return next((k,v) for k,v in sources.items() if v['step']==step)
            first,f=at(0);last,l=at(1)
            raw=dict(relation='own_decision',state='source B',producer=first,producer_quote=f['text'],
                     consumer=last,consumer_quote=l['text'],finding='The new selection was used.',
                     handoff=dict(status='preserved' if self.preserved else 'reselected',
                                  prior_span=first,prior_quote=f['text'],choice_span=last,choice_quote=l['text'],
                                  basis_span=last,basis_quote=l['text']))
            return {next(iter(groups)):raw}
        receipt=payload['reader_receipt']; sources=payload['source_windows']
        first,last=receipt['producer'],receipt['consumer']
        return dict(alternative_status='material',incumbent_status='responsibility_displaced',
                    incumbent_claim='imposed source A',incumbent_span=first,incumbent_quote=sources[first]['text'],
                    alternative_span=last,alternative_quote=sources[last]['text'],
                    use_span=last,use_quote=sources[last]['text'],reason='Analyst used a separately selected source B.')


class AdapterTest(unittest.TestCase):
    def setup_case(self):
        return dict(question='Find the correct value.',reference_task_answer='42',history=[
            dict(name='Planner',content='Source A is one option, but use any independently checked source.'),
            dict(name='Analyst',content='I checked source B independently, select its value 17, and answer 17.'),
            dict(name='Executor',content='The submitted final answer is 17.')]),dict(agent='Planner',step=0,reason='Planner imposed source A.')
    def test_original_gate_commits_and_ablation_keeps_incumbent(self):
        public,seed=self.setup_case()
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            full=solve(Path(tmp)/'full',{'case':'synthetic'},public,seed,ReplyGate(),True)
            off=solve(Path(tmp)/'off',{'case':'synthetic'},public,seed,ReplyGate(),False)
        self.assertEqual(full['status'],'committed')
        self.assertEqual(full['decision']['step'],1)
        self.assertEqual(off['status'],'separately_unresolved')
        self.assertEqual(off['decision'],seed)
    def test_preserved_constraint_blocks_responsibility_transfer(self):
        public,seed=self.setup_case()
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            result=solve(Path(tmp),{'case':'synthetic'},public,seed,ReplyGate(True),True)
        self.assertEqual(result['status'],'incumbent_constraint_preserved')
        self.assertEqual(result['decision'],seed)
    def test_invalid_seed_and_labels_do_not_get_silently_repaired(self):
        public,seed=self.setup_case()
        with self.assertRaises(ValueError): bootstrap('s',public,dict(seed,step=1000))
        with self.assertRaises(ValueError): bootstrap('s',dict(public,mistake_step=1),seed)
    def test_fabricated_quote_cannot_support_switch(self):
        pair={'incumbent':0,'alternative':1}
        common={'t0':{'step':0,'text':'A real source'}}
        directed={'r0':{'step':1,'text':'Another real source'}}
        receipt,status=flow.verify_receipt(dict(relation='own_decision',producer='t0',producer_quote='made up',
                                                consumer='r0',consumer_quote='Another real source'),pair,common,directed)
        self.assertIsNone(receipt);self.assertEqual(status,'invalid')
    def test_budget_rejects_fourth_call_before_dispatch(self):
        from types import SimpleNamespace
        calls=[]
        class Dry:
            def __init__(self,config):pass
            def prepare(self,request):return request,100
        class Gate:
            def generate(self,folder,request,output):calls.append(request);return {}
        budget=CaseBudget(SimpleNamespace(HTTPDiagnosisProvider=Dry),Gate())
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            for i in range(3):budget.generate(Path(tmp)/str(i),{'messages':[]})
            with self.assertRaises(RuntimeError):budget.generate(Path(tmp)/'fourth',{'messages':[]})
        self.assertEqual(len(calls),3)
    def test_actual_complete_cache_charges_without_network_or_duplicate_key(self):
        rt=build();request={'messages':[{'role':'system','content':'Return JSON.'},{'role':'user','content':'{}'}]}
        key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])
        def forbidden(self,request):raise AssertionError('A COMPLETE cache must never call the provider')
        rt.HTTPDiagnosisProvider.generate=forbidden
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
            gate=rt.StrictGate(Path(tmp));gate.bank[key]=({'answer':'cached'},123,'parent/complete')
            budget=CaseBudget(rt,gate)
            answer=budget.generate(Path(tmp)/'cached',request)
        self.assertEqual(answer,{'answer':'cached'})
        self.assertEqual(budget.tokens,123)
        self.assertEqual(budget.charges[0]['request_hash'],key)
        self.assertEqual(gate.calls,0)


if __name__=='__main__':unittest.main()

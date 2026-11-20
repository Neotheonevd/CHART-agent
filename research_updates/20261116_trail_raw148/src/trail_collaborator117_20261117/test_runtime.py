from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest
from runtime import *


class PortBoundaries(unittest.TestCase):
    def temp(self):
        temporary=tempfile.TemporaryDirectory(dir=ROOT/'runs');self.addCleanup(temporary.cleanup)
        path=Path(temporary.name).resolve();assert path.is_relative_to(ROOT/'runs');return path
    def test_shared_prefix_cost_is_charged_to_both_arms(self):
        rt=build();ns=rt.case_run.__globals__;calls=[]
        class FakeModel:
            def __init__(self,gate,folder,calls=24,token_cap=600000):
                self.calls=0;self.used_tokens=0;self.unknown_reserved_tokens=0;self.folder=folder
            def generate(self,request):
                self.calls+=1;self.used_tokens+=10;calls.append(str(self.folder))
                system=request['messages'][0]['content'];payload=json.loads(request['messages'][1]['content'])
                if system.startswith('Produce an exhaustive'):
                    span=payload['span_catalogue'][0]
                    return dict(errors=[dict(category='Formatting Errors',location=span['span'],evidence_handle=span['evidence'][0]['id'],description='bad format')],scores=[])
                if system.startswith('You are the Relation Expert') or system.startswith('You are an independent local'):
                    return dict(additional_candidates=[],relations=[])
                if system.startswith('You are the Judger.'):return dict(comparisons=[])
                return dict(edits=[],used_read_handles=[])
        ns['Model']=FakeModel;out=self.temp()
        events=[dict(span_id='a',internal_step=0,name='model',content='Malformed arguments shown here.',structure=dict(parent=None,kind='LLM',links=[]))]
        save(out/'public.json',events)
        result=rt.case_run(out,dict(case='a',file='public.json'),SimpleNamespace(),{a:{} for a in rt.ARMS},preserve_local=True)
        self.assertEqual(len(calls),10)
        for arm in rt.ARMS:
            self.assertIsNone(result[arm]['error']);self.assertEqual(result[arm]['logical_calls'],7);self.assertEqual(result[arm]['tokens'],70)
            self.assertEqual(result[arm]['prediction']['errors'][0]['location'],'a')
    def gate(self,unknown=False):
        rt=build();out=self.temp();dispatched=[];ns=rt.case_run.__globals__
        def provider(folder,calls,tokens,timeout_seconds=60,max_output_tokens=4096):
            p=rt.HTTPDiagnosisProvider(HTTPConfig(dry_run=False,max_calls=calls,max_total_tokens=tokens,max_output_tokens=max_output_tokens,journal_path=str(folder/'api.json')))
            def generate(request):
                body,reserve=p.prepare(request);dispatched.append(body);p.calls=1
                p.receipts=[dict(status='UNKNOWN' if unknown else 'COMPLETE',request_hash=rt.digest(body),reserved_tokens=reserve)]
                if unknown:
                    p.blocked_unknown=True;p.unknown_reserved_tokens=reserve;p._persist();raise RuntimeError('Synthetic uncertainty')
                p.used_tokens=17;p._persist();return dict(errors=[])
            p.generate=generate;return p
        ns['provider']=provider;gate=rt.StrictGate(out)
        return rt,out,gate,dispatched
    def test_concurrent_identical_requests_dispatch_once_but_charge_both(self):
        rt,out,gate,dispatched=self.gate();barrier=threading.Barrier(2)
        request=dict(messages=[dict(role='user',content='Return JSON {}')])
        def worker(i):barrier.wait(timeout=3);return gate.generate(out/str(i),request)
        with ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(worker,[0,1]))
        self.assertEqual(len(dispatched),1);self.assertEqual(gate.calls,1);self.assertEqual(result,[{'errors':[]},{'errors':[]}])
        self.assertEqual([gate.accounting(out/str(i))['logical_tokens'] for i in (0,1)],[17,17])
    def test_first_unknown_stops_new_requests_and_keeps_reservation(self):
        rt,out,gate,dispatched=self.gate(unknown=True)
        with self.assertRaises(RuntimeError):gate.generate(out/'a',dict(messages=[dict(role='user',content='Return JSON {}')]))
        self.assertTrue(gate.stop);self.assertGreater(gate.reserved,0)
        with self.assertRaises(RuntimeError):gate.generate(out/'b',dict(messages=[dict(role='user',content='Return JSON second')]))
        self.assertEqual(len(dispatched),1)
    def test_public_adapter_removes_loader_answers_but_retains_model_outputs(self):
        rt=build();out=self.temp()
        raw=dict(spans=[dict(span_id='root',span_name='loader',timestamp='1',span_attributes=dict(expected_answer='secret answer'),
            child_spans=[dict(span_id='m',span_name='LiteLLMModel.__call__',timestamp='2',parent_span_id='root',
                span_attributes={'input.value':'question','output.value':'model answer','openinference.span.kind':'LLM'})])])
        save(out/'trace.json',raw);public,meta=rt.trail_public(out/'trace.json')
        self.assertEqual(len(public['history']),1);self.assertNotIn('secret answer',json.dumps(public));self.assertIn('model answer',json.dumps(public))
        self.assertEqual(meta['span_ids'],{0:'m'})


if __name__=='__main__':unittest.main()

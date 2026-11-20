import copy
import json
import unittest
from types import SimpleNamespace
from pathlib import Path
from study_graph import BoundaryGate,request_hash

class Tests(unittest.TestCase):
    def setUp(self):
        class Provider:
            def __init__(self,*args):pass
            def prepare(self,request):return request,1
        self.rt=SimpleNamespace(HTTPDiagnosisProvider=Provider);self.calls=[]
        self.inner=SimpleNamespace(bank={},invalid_bank={},generate=lambda *a,**kw:self.calls.append(a))
        self.template={'messages':[{'role':'system','content':'fixed final prompt'},{'role':'user','content':json.dumps({'reader_receipt':None,'source_windows':{'r0':'frozen evidence'}},ensure_ascii=False)}]}
        self.reader={'messages':[{'role':'system','content':'frozen Reader'},{'role':'user','content':'{}'}]}
        self.manifest={'original_slots':{'case/route_parent/after':request_hash(self.rt,self.template)},
                       'new_reader_slots':{'case/route_graph':request_hash(self.rt,self.reader)},
                       'final_templates':{'case/route_graph':self.template}}
        self.gate=BoundaryGate(self.rt,self.inner,self.manifest)
    def test_frozen_reader_accepted_but_other_case_blocked(self):
        self.gate.generate(Path('case/route_graph/judge'),self.reader)
        with self.assertRaises(AssertionError):self.gate.generate(Path('other/route_graph/judge'),self.reader)
        self.assertEqual(len(self.calls),1)
    def test_final_only_changes_receipt_not_sources(self):
        request=copy.deepcopy(self.template);body=json.loads(request['messages'][1]['content']);body['reader_receipt']={'basis_graph':{'status':'bound'}}
        request['messages'][1]['content']=json.dumps(body,ensure_ascii=False)
        self.gate.generate(Path('case/route_graph/after'),request)
        body['source_windows']['r0']='substituted evidence';request['messages'][1]['content']=json.dumps(body,ensure_ascii=False)
        with self.assertRaises(AssertionError):self.gate.generate(Path('case/route_graph/after'),request)
        self.assertEqual(len(self.calls),1)
    def test_missing_old_response_cannot_send_live(self):
        with self.assertRaises(AssertionError):self.gate.generate(Path('case/route_parent/after'),self.template)
        self.assertFalse(self.calls)
    def test_control_cannot_use_changed_reader(self):
        with self.assertRaises(AssertionError):self.gate.generate(Path('case/route_parent/judge'),self.reader)
        self.assertFalse(self.calls)

if __name__=='__main__':unittest.main()

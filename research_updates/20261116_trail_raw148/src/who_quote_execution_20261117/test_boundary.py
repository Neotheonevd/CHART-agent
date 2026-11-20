import unittest
from pathlib import Path
from types import SimpleNamespace
from occurrence_adapter import BoundaryGate,digest


class Tests(unittest.TestCase):
    def fixture(self):
        class Provider:
            def __init__(self,*args):pass
            def prepare(self,request):return request,10
        self.calls=[]
        inner=SimpleNamespace(bank={},invalid_bank={},generate=lambda *args,**kwargs:self.calls.append(args))
        return SimpleNamespace(HTTPDiagnosisProvider=Provider),inner
    def test_changed_control_request_never_dispatches(self):
        rt,inner=self.fixture();old={'input':'old'};new={'input':'new'}
        gate=BoundaryGate(rt,inner,{'slots':{'case/route_parent/after':digest(old)},'new_request_hashes':[digest(new)]})
        with self.assertRaises(AssertionError):gate.generate(Path('case/route_parent/after'),new)
        self.assertFalse(self.calls)
    def test_missing_complete_source_never_falls_through_to_network(self):
        rt,inner=self.fixture();request={'input':'known'};key=digest(request)
        gate=BoundaryGate(rt,inner,{'slots':{'case/route_parent/before':key},'new_request_hashes':[]})
        with self.assertRaises(AssertionError):gate.generate(Path('case/route_parent/before'),request)
        self.assertFalse(self.calls)
    def test_only_prepared_variant_slot_accepts_new_request(self):
        rt,inner=self.fixture();request={'input':'annotated'};key=digest(request)
        gate=BoundaryGate(rt,inner,{'slots':{'case/route_indexed/after':key},'new_request_hashes':[key]})
        gate.generate(Path('case/route_indexed/after'),request)
        self.assertEqual(len(self.calls),1)
        with self.assertRaises(AssertionError):gate.generate(Path('another/route_indexed/after'),request)
        self.assertEqual(len(self.calls),1)


if __name__=='__main__':unittest.main()

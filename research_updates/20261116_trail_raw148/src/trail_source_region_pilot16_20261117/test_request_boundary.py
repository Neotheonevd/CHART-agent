import unittest
from study_region import slot


class FrozenRequestBoundary(unittest.TestCase):
    def setUp(self):
        self.manifest=dict(entries={'cases/a/full/call_01':dict(request_hash='cached')},new_requests={'cases/a/full/call_02':dict(request_hash='frozen-new')})
    def test_cached_body_drift_has_no_paid_fallback(self):
        self.assertEqual(slot('cases/a/full/call_01','cached',self.manifest),'cache')
        with self.assertRaises(ValueError):slot('cases/a/full/call_01','changed',self.manifest)
    def test_only_predeclared_new_body_and_slot_dispatch(self):
        self.assertEqual(slot('cases/a/full/call_02','frozen-new',self.manifest),'new')
        for rel,key in [('cases/b/full/call_02','frozen-new'),('cases/a/full/call_02','changed'),('cases/a/full/call_03','frozen-new')]:
            with self.assertRaises(ValueError):slot(rel,key,self.manifest)


if __name__=='__main__':unittest.main()

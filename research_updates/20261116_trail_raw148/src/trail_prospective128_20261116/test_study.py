import threading
import unittest
import tempfile
from pathlib import Path
from study import bounded_groups,owner_function,cohort,recover_records,save

class DispatchAndIsolation(unittest.TestCase):
    def test_unknown_finishes_inflight_sibling_but_stops_nextgroup(self):
        stop=threading.Event();barrier=threading.Barrier(2);started=[];finished=[]
        def worker(row,event):
            started.append(row);barrier.wait(timeout=3)
            return dict(case=row,stop_dispatch=row==0)
        bounded_groups(list(range(8)),worker,finished.append,stop,2)
        self.assertEqual(set(started),{0,1});self.assertEqual({r['case'] for r in finished},{0,1});self.assertTrue(stop.is_set())
    def test_completed_rejection_does_not_drop_latercases(self):
        done=[];stop=threading.Event()
        bounded_groups(list(range(5)),lambda row,event:dict(case=row,status='input_limit_rejected' if row==1 else 'parsed',stop_dispatch=False),done.append,stop,2)
        self.assertEqual({r['case'] for r in done},set(range(5)))
    def test_frozen_scope_and_pure_owner_loading(self):
        rows,excluded=cohort();self.assertEqual(len(rows),128);self.assertEqual(sum(map(len,excluded.values())),20)
        scope=owner_function().__globals__
        self.assertNotIn('load',scope);self.assertNotIn('ROOT',scope);self.assertNotIn('score',scope)
    def test_dispatched_request_without_case_summary_is_not_unattempted(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            save(out/'a/api.json',dict(calls=1,used_tokens=0,unknown_reserved_tokens=123,
                rejected_unmetered_reserved_tokens=0,receipts=[dict(status='IN_FLIGHT')]))
            recovered=recover_records([dict(case='a',domain='GAIA'),dict(case='b',domain='GAIA')],out)
            self.assertEqual(len(recovered),1);self.assertEqual(recovered[0]['physical_calls'],1)
            self.assertEqual(recovered[0]['unknown_reserved_tokens'],123)
            self.assertTrue(recovered[0]['stop_dispatch']);self.assertIsNone(recovered[0]['prediction'])

if __name__=='__main__':unittest.main()

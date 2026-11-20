import unittest
from study_pair import check_slot,NEW_SCHEMA


class CacheBoundaries(unittest.TestCase):
    def test_changed_cached_request_cannot_fall_back_to_network(self):
        with self.assertRaises(ValueError):check_slot('cases/a/shared_local/call_01','changed',{'cases/a/shared_local/call_01':{'request_hash':'frozen'}},{'a'},{})
    def test_only_scheduled_full_comparison_and_final_can_be_new(self):
        body={'messages':[{'content':NEW_SCHEMA}]}
        self.assertEqual(check_slot('cases/a/full/call_01','x',{}, {'a'},body),'new')
        self.assertEqual(check_slot('cases/a/full/call_02','x',{}, {'a'},body),'new')
        for path in ('cases/b/full/call_01','cases/a/local_control/call_01','cases/a/full/call_03','cases/a/shared_draft/call_00'):
            with self.assertRaises(ValueError):check_slot(path,'x',{}, {'a'},body)
    def test_unchanged_old_schema_is_rejected_before_dispatch(self):
        with self.assertRaises(ValueError):check_slot('cases/a/full/call_01','x',{}, {'a'},{'messages':[{'content':'old'}]})


if __name__=='__main__':unittest.main()

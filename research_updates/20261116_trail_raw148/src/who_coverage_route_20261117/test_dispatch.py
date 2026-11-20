import unittest
from study_coverage import dispatch_mode


class DispatchTest(unittest.TestCase):
    def setUp(self):self.m={'slots':{'a/before':'b','a/judge':'j','a/after':'f','z/judge':'z'},'eligible':['a'],'entries':{'b':{},'j':{},'f':{},'z':{}},'new_reader_hashes':{'a':'new_j'}}
    def test_control_change_and_unchanged_case_are_blocked(self):
        with self.assertRaises(ValueError):dispatch_mode('a','route_off','judge','new_j',self.m)
        with self.assertRaises(ValueError):dispatch_mode('z','coverage','judge','changed',self.m)
    def test_only_frozen_eligible_reader_and_final_can_be_new(self):
        self.assertEqual(dispatch_mode('a','coverage','judge','new_j',self.m),'new')
        self.assertEqual(dispatch_mode('a','coverage','after','new_f',self.m),'new')
        with self.assertRaises(ValueError):dispatch_mode('a','coverage','judge','unexpected',self.m)
        with self.assertRaises(ValueError):dispatch_mode('a','coverage','before','changed',self.m)


if __name__=='__main__':unittest.main()

import unittest
from pack import pack,unpack,TEXT,ESCAPE

class Roundtrip(unittest.TestCase):
    def test_identity_markers_unicode_and_duplicate_occurrences(self):
        text='原始证据\n'+('x'*500)
        value={'spans':[{'span_id':'a','text':text},{'span_id':'b','text':text}],
            'literal':{TEXT:'t1'},'nested':{ESCAPE:{TEXT:'literal'}},'types':[None,True,0,1.5,'']}
        encoded=pack(value)
        self.assertEqual(unpack(encoded),value)
        self.assertEqual(len(encoded['shared_texts']),1)
        self.assertEqual([s['span_id'] for s in encoded['trace']['spans']],['a','b'])
    def test_distinct_near_match_is_not_merged(self):
        a='a'*300;value=[a,a,a+'b']
        encoded=pack(value)
        self.assertEqual(unpack(encoded),value)
        self.assertEqual(encoded['trace'][2],a+'b')

if __name__=='__main__':unittest.main()

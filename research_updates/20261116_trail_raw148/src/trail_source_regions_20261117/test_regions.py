import unittest
from source_regions import *


class RegionBoundary(unittest.TestCase):
    def test_embedded_field_name_does_not_change_real_boundaries(self):
        text,fields=fields_for({'input.value':'quoted output.value:\nfake emitted event','output.value':'actual emitted event'},renderer())
        event={'content':text};region={'fields':fields}
        quote='output.value:\nfake emitted event';at=text.index(quote)
        self.assertEqual(classify(quote,at,event,region)['region'],'received_input_only')
        at=fields[1]['value_start'];quote=text[at:]
        self.assertEqual(classify(quote,at,event,region)['region'],'emitted_output_only')
    def test_mixed_boundary_not_forced_into_single_owner(self):
        text,fields=fields_for({'input.value':'context','output.value':'result'},renderer())
        self.assertEqual(classify(text,0,{'content':text},{'fields':fields})['region'],'input_and_output')
    def test_wrong_quote_offset_is_rejected(self):
        text,fields=fields_for({'input.value':'context','output.value':'result'},renderer())
        with self.assertRaises(AssertionError):classify('result',0,{'content':text},{'fields':fields})


if __name__=='__main__':unittest.main()

from decimal import Decimal as D
from pathlib import Path
import tempfile
import unittest

from ledger import Bill, Call, buckets, read_export, requests, seconds


class MatchingTests(unittest.TestCase):
    def test_time_resolves_duplicate_token_pairs_and_excludes_simultaneous_other_usage(self):
        calls=[Call(D(10),D(11),90,7),Call(D(50),D(51),90,7)]
        bills=[Bill(D(10),D(12),90,7,D("0.012")),Bill(D(50),D(52),90,7,D("0.023")),Bill(D(10),D(12),91,7,D("99"))]
        r=requests(calls,bills,"during")
        self.assertEqual((r["uniquely_linked_calls"],r["conditional_charge_cny"],r["rows_outside_feasible_groups"]),(2,"0.035",1))

    def test_shared_row_capacity_and_indistinguishable_exchange(self):
        calls=[Call(D(0),D(2),80,5),Call(D(0),D(2),80,5)]
        a=Bill(D(0),D(5),80,5,D("0.3"))
        b=Bill(D(0),D(5),80,5,D("0.7"))
        self.assertIsNone(requests(calls,[a],"during")["conditional_charge_cny"])
        result=requests(calls,[a,b],"during")
        self.assertEqual((result["ambiguous_row_identity_calls"],result["conditional_charge_cny"]),(2,"1.0"))
        self.assertIsNone(requests(calls,[a,b,b],"during")["conditional_charge_cny"])

    def test_edge_must_extend_to_a_global_matching(self):
        calls=[Call(D(0),D(3),11,2),Call(D(0),D(1),11,2)]
        bills=[Bill(D(0),D(2),11,2,D("0.6")),Bill(D(2),D(4),11,2,D("0.4"))]
        self.assertEqual(requests(calls,bills,"during")["uniquely_linked_calls"],2)

    def test_aggregate_requires_complete_counts_tokens_and_exclusive_time_assignment(self):
        calls=[Call(D(1),D(9),14,4),Call(D(8),D(11),22,3)]
        a=Bill(D(0),D(10),14,4,D("0.1"))
        b=Bill(D(10),D(20),22,3,D("0.2"))
        self.assertEqual(buckets(calls,[a,b],"finish")["conditional_charge_cny"],"0.3")
        self.assertIsNone(buckets(calls,[a,b],"during")["conditional_charge_cny"])
        self.assertIsNone(buckets(calls,[a,Bill(D(10),D(20),25,3,D("0.2"),2)],"finish")["conditional_charge_cny"])
        with self.assertRaises(ValueError):
            buckets(calls,[a,a],"finish")

    def test_export_column_mapping_and_timezone(self):
        self.assertEqual(seconds("2026-11-10T14:50:00+08:00"),seconds("2026-11-10T06:50:00Z"))
        with self.assertRaises(ValueError):
            seconds("2026-11-10T06:50:00")
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/"provider.csv"
            file.write_text("起点,end,输入,output_tokens,实扣\n2026-11-10T06:50:00Z,2026-11-10T06:51:00Z,99,8,0.000021\n",
                            encoding="utf-8-sig")
            rows=read_export(file,{"begin":"起点","input_tokens":"输入","charge_cny":"实扣"},False)
        self.assertEqual((rows[0].inputs,rows[0].outputs,rows[0].fee),(99,8,D("0.000021")))


if __name__=="__main__":
    unittest.main()

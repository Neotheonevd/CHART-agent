"""Regression checks at the actual boundary between fresh Who&When decisions and their evidence."""
import unittest
from copy import deepcopy
import source_retention as rule
from trace_banks import KIT, OUT, deployed, load


class SourceRetentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public = load(KIT / "inputs/public.json")
        cls.record = load(OUT / "fresh/observations.json")
        cls.engine = deployed.study.a

    def observed(self, case, public=None, record=None):
        item = record or self.record[case]
        return rule.signals(public or self.public[case],item,item["stages"]["terminal"],self.engine)

    def test_same_result_page_after_click(self):
        case = "Hand-Crafted-52"
        signals = self.observed(case)
        self.assertIn("unchanged_page",signals)
        self.assertEqual(signals["unchanged_page"]["origin"]["step"],4)
        self.assertEqual(signals["unchanged_page"]["outcome"]["step"],16)

    def test_uncompared_third_step_cannot_displace_a_defended_source_without_a_new_witness(self):
        case = "Algorithm-Generated-76"
        signals = self.observed(case)
        self.assertIn("defended_incumbent",signals)
        self.assertEqual(signals["defended_incumbent"]["origin"]["step"],5)
        record = deepcopy(self.record[case])
        record["review"]["pair"]["alternative"] = record["stages"]["terminal"]["step"]
        self.assertNotIn("defended_incumbent",self.observed(case,record=record))

    def test_changed_outcome_page_and_wrong_original_speaker(self):
        case = "Hand-Crafted-52"
        public = deepcopy(self.public[case])
        step = self.record[case]["stages"]["terminal"]["step"]
        text = public["history"][step]["content"]
        page = self.engine.b.entry.nav.parse_page(text)
        public["history"][step]["content"] = text.replace(page.url,"https://example.org/new-result")
        self.assertNotIn("unchanged_page",self.observed(case,public=public))
        record = deepcopy(self.record[case])
        record["stages"]["seed"]["agent"] = "unrecorded speaker"
        self.assertFalse(self.observed(case,record=record))


if __name__ == "__main__":
    unittest.main()

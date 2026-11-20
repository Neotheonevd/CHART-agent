import unittest
from reference_metadata import *


class MetadataTests(unittest.TestCase):
    def data(self):
        rows=load(PARENT_DONE/'COHORT.json');p=load(PARENT_DONE/rows[0]['case']/'PACKET.json');ds=load(PARENT_DONE/'PLANNING_DISPOSITIONS.json')
        return p,json.loads(load(Path(ds[1]['origin'])/'RESULT.json')['content'])
    def test_original_flat_guidance_is_preserved(self):
        p,raw=self.data();plan,diag=validate_operational(raw,p,'flat_facts')
        self.assertTrue(diag['invalid'])
        for k,v in raw.items():self.assertEqual(plan[k],v)
    def test_factual_source_gate_still_applies(self):
        p,raw=self.data();raw['used_source_ids']=['nonexistent']
        with self.assertRaises(ValueError):validate_operational(raw,p,'flat_facts')
    def test_user_tool_privilege_still_applies(self):
        p,raw=self.data();raw['probe']=dict(kind='repair',actor='agent',tool='toggle_roaming',observable='phone')
        with self.assertRaises(ValueError):validate_operational(raw,p,'flat_facts')
    def test_every_graph_plan_is_unchanged(self):
        ds=load(PARENT_DONE/'PLANNING_DISPOSITIONS.json')
        for d in ds:
            if d['arm']!='entity_graph':continue
            p=load(PARENT_DONE/d['case']/'PACKET.json');raw=json.loads(load(Path(d['origin'])/'RESULT.json')['content'])
            plan,diag=validate_operational(raw,p,'entity_graph');self.assertFalse(diag['invalid']);self.assertEqual(plan,load(PARENT_DONE/d['case']/'entity_graph/PLAN.json'))


if __name__=='__main__':unittest.main()

import unittest
from study_graph import *


class StudyTests(unittest.TestCase):
    def packet(self):
        e,g=build([dict(role='user',content='Current network report')]);return dict(evidence=e,entity_graph=g,policy='same policy',permitted_tools=dict(agent=['get_data_usage'],user=['check_network_status','toggle_roaming']))
    def test_graph_removal_preserves_every_common_field(self):
        p=self.packet();full=plan_payload(p,'entity_graph');del full['entity_graph'];self.assertEqual(full,plan_payload(p,'flat_facts'))
    def test_plan_cannot_bind_missing_sources_or_wrong_role(self):
        p=self.packet();raw=dict(guidance='Inspect',used_fact_ids=[],used_source_ids=['m0'],used_link_ids=[],challenged_claim={},branches={},probe=dict(kind='inspection',actor='agent',tool='check_network_status',observable='phone'))
        with self.assertRaises(ValueError):validate_plan(raw,p,'flat_facts')
        raw['probe']=dict(kind='inspection',actor='user',tool='check_network_status',observable='phone');self.assertEqual(validate_plan(raw,p,'flat_facts')['probe'],raw['probe'])
        raw['used_source_ids']=['absent']
        with self.assertRaises(ValueError):validate_plan(raw,p,'flat_facts')
    def test_flat_plan_cannot_claim_use_of_absent_graph(self):
        raw=dict(guidance='Inspect',used_fact_ids=[],used_source_ids=['m0'],used_link_ids=['e0'],challenged_claim={},branches={},probe=None)
        with self.assertRaises(ValueError):validate_plan(raw,self.packet(),'flat_facts')
    def test_repair_is_not_inspection_or_agent_user_privilege(self):
        raw=dict(guidance='Ask user, following policy',used_fact_ids=[],used_source_ids=['m0'],used_link_ids=[],challenged_claim={},branches={},probe=dict(kind='inspection',actor='user',tool='toggle_roaming',observable='setting'))
        with self.assertRaises(ValueError):validate_plan(raw,self.packet(),'flat_facts')
        raw['probe']['kind']='repair';self.assertEqual(validate_plan(raw,self.packet(),'flat_facts')['probe']['kind'],'repair')
        raw['probe']['actor']='agent'
        with self.assertRaises(ValueError):validate_plan(raw,self.packet(),'flat_facts')


if __name__=='__main__':unittest.main()

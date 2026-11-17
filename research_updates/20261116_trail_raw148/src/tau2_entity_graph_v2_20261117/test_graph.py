import unittest
from entity_graph import *


def receipt(name,args,value,i=0,error=None):
    return [dict(role='assistant',tool_calls=[dict(id='c'+str(i),name=name,arguments=args)]),
        dict(role='tool',requestor='assistant',id='c'+str(i),error=error,content=value if isinstance(value,str) else json.dumps(value))]


class GraphTests(unittest.TestCase):
    def test_wrong_line_success_does_not_enable_other_line(self):
        history=receipt('get_details_by_id',{'id':'L2'},{'line_id':'L2','roaming_enabled':False})
        history+=receipt('enable_roaming',{'line_id':'L1'},'Roaming enabled successfully',1)
        data,_=build(history);self.assertFalse(data['latest_observed_fields']['line:L2']['roaming_enabled']['value']);self.assertTrue(data['latest_observed_fields']['line:L1']['roaming_enabled']['value'])
    def test_customer_contact_is_not_automatically_line_identity(self):
        history=receipt('get_customer_by_phone',{'phone_number':'777-222-3333'},{'customer_id':'C','phone_number':'777-222-3333','line_ids':['L1','L2']})
        history+=receipt('get_details_by_id',{'id':'L1'},{'line_id':'L1','phone_number':'777-222-1111'},1)
        data,_=build(history);self.assertEqual(data['identity_queries'][0]['identity_status'],'not_established')
        history+=receipt('get_details_by_id',{'id':'L2'},{'line_id':'L2','phone_number':'7772223333'},2)
        data,_=build(history);self.assertEqual(data['identity_queries'][0]['matching_observed_lines'],['line:L2'])
    def test_two_matching_lines_remain_ambiguous(self):
        h=receipt('get_customer_by_phone',{'phone_number':'7772223333'},{'customer_id':'C','line_ids':['L1','L2']})
        for i,line in enumerate(('L1','L2'),1):h+=receipt('get_details_by_id',{'id':line},{'line_id':line,'phone_number':'7772223333'},i)
        c,_=build(h);self.assertEqual(c['identity_queries'][0]['identity_status'],'ambiguous')
    def test_unexecuted_request_and_error_do_not_establish_effect(self):
        h=receipt('enable_roaming',{'line_id':'L1'},'Roaming enabled successfully',error='denied')
        h+=receipt('disable_roaming',{'line_id':'L2'},'Roaming disabled successfully',1)[:1]
        c,_=build(h);self.assertFalse(c['observations'])
    def test_later_observation_replaces_effect_but_retains_lineage(self):
        h=receipt('enable_roaming',{'line_id':'L1'},'Roaming enabled successfully')
        h+=receipt('get_details_by_id',{'id':'L1'},{'line_id':'L1','roaming_enabled':False},1)
        c,g=build(h);self.assertFalse(c['latest_observed_fields']['line:L1']['roaming_enabled']['value']);self.assertEqual(len(c['observations']),2)
        self.assertTrue(any(e['kind']=='later_observation_for_same_entity_field' for e in g['edges']))
    def test_missing_plan_limit_not_borrowed_from_another_plan(self):
        h=receipt('get_details_by_id',{'id':'L1'},{'line_id':'L1','plan_id':'P2','data_used_gb':99})
        h+=receipt('get_details_by_id',{'id':'P1'},{'plan_id':'P1','data_limit_gb':1000},1)
        c,_=build(h);self.assertNotIn('plan:P2',c['latest_observed_fields']);self.assertNotIn('data_limit_gb',c['latest_observed_fields']['line:L1'])
        self.assertEqual(c['joins'][0]['target'],'plan:P2')
    def test_new_refuel_is_result_not_requested_amount(self):
        h=receipt('get_data_usage',{'line_id':'L1'},{'line_id':'L1','data_refueling_gb':'2.0','data_used_gb':'3.0','data_limit_gb':'4.0'})
        h+=receipt('refuel_data',{'line_id':'L1','gb_amount':1.0},{'new_data_refueling_gb':'3.0','message':'success'},1)
        c,_=build(h);self.assertEqual(c['latest_observed_fields']['line:L1']['data_refueling_gb']['value'],'3.0')
    def test_private_user_result_and_agent_claim_are_not_observations(self):
        h=[dict(role='user',tool_calls=[dict(id='u1',name='check_network_status',arguments={})]),dict(role='tool',requestor='user',id='u1',content='PRIVATE_TELEMETRY'),dict(role='assistant',content='All lines work.')]
        c,_=build(h);self.assertNotIn('PRIVATE_TELEMETRY',json.dumps(c));self.assertFalse(c['observations']);self.assertEqual(c['sources']['m2']['kind'],'assistant_claim')
    def test_mismatched_native_entity_cannot_join(self):
        h=receipt('get_details_by_id',{'id':'L1'},{'line_id':'L2','roaming_enabled':True})
        c,_=build(h);self.assertFalse(c['observations']);self.assertEqual(c['rejected_structural_joins'][0]['reason'],'request_result_entity_mismatch')


if __name__=='__main__':unittest.main()

import unittest
from entity_skill import *


class EntityTests(unittest.TestCase):
    def source(self):return {'u':dict(kind='user_reported',message_index=4,text='My phone data roaming is off. I am in Rome.')}
    def raw(self):return dict(facts=dict(device=dict(value='disabled',source='u',quote='My phone data roaming is off.'),abroad=dict(value='yes',source='u',quote='I am in Rome.')))
    def test_review_denies_literal_but_unsupported_claim(self):
        facts,evidence,rejected=reviewed_facts(self.raw(),dict(support=dict(device=dict(supported=True),abroad=dict(supported=False))),self.source())
        self.assertEqual(facts['device'],'disabled');self.assertEqual(facts['abroad'],'unknown');self.assertEqual(facts['fresh'],'yes')
    def test_review_cannot_introduce_fact(self):
        facts,_,_=reviewed_facts({},dict(support=dict(device=dict(supported=True))),self.source());self.assertEqual(facts['device'],'unknown')
    def test_review_does_not_bypass_quotation(self):
        raw=self.raw();raw['facts']['device']['quote']='made-up quotation'
        facts,_,_=reviewed_facts(raw,dict(support=dict(device=dict(supported=True))),self.source());self.assertEqual(facts['device'],'unknown');self.assertEqual(facts['fresh'],'no')
    def test_missing_review_fails_closed(self):
        facts,_,_=reviewed_facts(self.raw(),{},self.source());self.assertTrue(all(v=='unknown' for k,v in facts.items() if k!='fresh'))
    def test_single_action_primitives(self):
        self.assertIn('check_network_status',one_action('inspect_device','mms'));self.assertNotIn('toggle_roaming',one_action('inspect_device','mms'))
        text=one_action('enable_device','mms');self.assertIn('toggle_roaming',text);self.assertNotIn('can_send_mms',text);self.assertNotIn('run_speed_test',text)
        self.assertIn('can_send_mms',verify_capability('mms'));self.assertNotIn('toggle_roaming',verify_capability('mms'))


if __name__=='__main__':unittest.main()

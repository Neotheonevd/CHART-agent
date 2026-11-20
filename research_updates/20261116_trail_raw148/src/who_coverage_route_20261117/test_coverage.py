import unittest
from coverage_route import *


class CoverageTest(unittest.TestCase):
    def case(self):
        authored='Begin report.\n'+'prefix material\n'*90+'source_data = [1, 9]\nwrite_file("record.csv", source_data)\n'+'closing notes\n'*90
        history=[dict(name='Designer',content=authored),dict(name='Executor',content='The executed record.csv output is 1, 9.'),
                 dict(name='Reviewer',content='I use record.csv to conclude 1.'),dict(name='Reviewer',content='The submitted conclusion is 1.'),
                 dict(name='Coordinator',content='Finished.')]
        packet={'incumbent':{'step':0},'original_events':[{'step':0,'speaker':'Designer','excerpts':[
            {'id':'0a','text':authored[:550]},{'id':'0b','text':authored[-550:]}]}]}
        fact={'alternative':1,'consumer_step':2,'pivot':2,'search_term':'record.csv','kind':'origin','hypothesis':'Compare authored input with emitted output.'}
        return history,packet,fact
    def test_replaces_redundant_read_with_definition_without_losing_old_sources(self):
        history,packet,fact=self.case();plan,audit=plan_for(history,packet,fact)
        self.assertTrue(audit['changed']);self.assertEqual(audit['replaced_slot'],1)
        reads=flow.run_plan(history,plan,fact,{'incumbent':0,'alternative':1})
        self.assertIn('source_data = [1, 9]',reads[1]['text'])
        old=flow.run_plan(history,FixedTrial().plans(fact)[0],fact,{'incumbent':0,'alternative':1})
        self.assertTrue(all(covered(r,[*common_sources(history,packet).values(),*reads]) for r in old))
    def test_keeps_nonredundant_reads(self):
        history,packet,fact=self.case()
        history[2]['content']='record.csv contains a new independently verified value.\n'+'unrelated end notes\n'*90
        plan,audit=plan_for(history,packet,fact)
        self.assertFalse(audit['changed']);self.assertEqual(plan,FixedTrial().plans(fact)[0])
    def test_identical_words_in_different_steps_are_not_same_source(self):
        self.assertFalse(covered({'step':1,'text':'same words'},[{'step':2,'text':'same words'}]))
    def test_no_exact_query_does_not_guess_an_authorship_window(self):
        history,packet,fact=self.case();fact['search_term']='a_missing_file.csv'
        _,audit=plan_for(history,packet,fact);self.assertFalse(audit['changed'])
        self.assertEqual(audit['reason'],'literal_query_absent_from_incumbent')
    def test_already_visible_definition_keeps_original_route(self):
        history,packet,fact=self.case();history[0]['content']='I wrote record.csv with values 1,9.'
        packet['original_events'][0]['excerpts']=[{'id':'0a','text':history[0]['content']}]
        _,audit=plan_for(history,packet,fact);self.assertFalse(audit['changed'])
    def test_tool_owned_failure_is_retained_and_not_actor_banned(self):
        history,packet,fact=self.case();history[1]={'name':'Computer_terminal','content':'record.csv was rejected: service checksum implementation failed.'}
        plan,audit=plan_for(history,packet,fact);reads=flow.run_plan(history,plan,fact,{'incumbent':0,'alternative':1})
        self.assertTrue(covered({'step':1,'text':history[1]['content']},[*common_sources(history,packet).values(),*reads]))
        history[1]['name']='UnseenService';plan2,audit2=plan_for(history,packet,fact)
        self.assertEqual(plan,plan2);self.assertEqual(audit['changed'],audit2['changed'])
    def test_control_uses_same_planning_work_but_keeps_original_reads(self):
        history,packet,fact=self.case();new=CoverageTrial(history,packet,True);old=CoverageTrial(history,packet,False)
        new_plan,_=new.plans(fact);old_plan,_=old.plans(fact)
        self.assertNotEqual(new_plan,old_plan);self.assertEqual(new.route_receipt,old.route_receipt)
        self.assertLessEqual(new.route_receipt['host_window_previews'],7)


if __name__=='__main__':unittest.main()

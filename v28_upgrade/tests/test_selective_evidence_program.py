"""Offline current-defect gating and schema-only drafting regressions."""
import copy
import unittest

from test_self_evidence_program import ScriptedProvider, fixture
from test_staged_evidence_program import StagedAPI, run as staged_run
from v28_rsi.core import original
from v28_rsi.selective_evidence_program_seed import NO_CURRENT_DEFECT, selective_evidence_program
from v28_rsi.self_evidence_program_seed import self_evidence_program


class CurrentContractFailureProvider(ScriptedProvider):
    fail_reader = True

    def generate(self, request):
        system = request['messages'][0]['content']
        if system.startswith('Act as the repair Reader.') and self.fail_reader:
            self.fail_reader = False
            self.calls += 1
            self.used_tokens += 100
            self.requests.append(copy.deepcopy(request))
            return {'queries':[{'name':None}]}
        response = super().generate(request)
        if system == original.SYSTEM:
            response['selected_event']['quote'] = 'Diagnostic query requires a named tool'
            self.self_decision = copy.deepcopy(response)
        return response


def selective_fixture(*, calls=5):
    agent,env,old_model,rows = fixture(calls=calls,replays=24)
    model = CurrentContractFailureProvider(old_model.contrast)
    agent.provider = model
    agent.seed = agent.u = selective_evidence_program()
    return agent,env,model,rows


class SelectiveEvidenceProgramTests(unittest.TestCase):
    def test_flat_unsuccessful_task_without_eligible_current_defect_costs_zero(self):
        agent,_,model,_ = selective_fixture()
        context = agent.context()
        context['revision_assay'] = True
        context['process_summary']['revision_evidence']['eligible_process_defects'] = []
        before = agent.u.hash
        result,_,_ = agent.invoke(agent.u,'revise',context,'no_current_defect')
        self.assertEqual(result,{'source':None,'deferred':True,'reason':NO_CURRENT_DEFECT})
        self.assertEqual((agent.calls,model.calls),(0,0))
        self.assertEqual(agent.u.hash,before)
        self.assertFalse(agent.incumbent['outcome']['success'])

    def test_new_actual_current_program_failure_reopens_two_stage_revision(self):
        agent,_,model,_ = selective_fixture()
        context = agent.context()
        context['revision_assay'] = True
        context['process_summary']['revision_evidence']['eligible_process_defects'] = []
        first,_,_ = agent.invoke(agent.u,'revise',context,'before_new_event')
        self.assertTrue(first['deferred'])
        failed,_,_ = agent.invoke(agent.u,'improve',agent.context(),'actual_current_contract_failure')
        self.assertEqual(failed['error']['type'],'ProgramError')
        record = next(r for r in reversed(agent.records)
                      if r.get('stage')=='program_execution' and r.get('error'))
        self.assertEqual(record['program_hash'],agent.u.hash)
        self.assertIn('Diagnostic query requires a named tool',record['error'])
        context = agent.context()
        context['revision_assay'] = True
        context['process_summary']['revision_evidence']['eligible_process_defects'] = [{
            'kind':'current_program_contract_failure','program_hash':record['program_hash'],
            'function':record['function'],'error_type':record['error_type'],'message':record['error']}]
        context['process_summary']['self_process_events'] = [{'stage':'program_execution_failure',
            'error':record['error'],'executed_source':agent.u.source}]
        before_calls,before_tokens = agent.calls,agent.logical_tokens
        result,_,_ = agent.invoke(agent.u,'revise',context,'after_new_event')
        self.assertIsInstance(result.get('source'),str)
        self.assertEqual(model.order,['self_diagnosis','compact_edit'])
        self.assertEqual((agent.calls-before_calls,agent.logical_tokens-before_tokens),(2,200))
        self.assertEqual(model.edit_payload['self_diagnosis'],model.self_decision)

    def test_task_archive_and_scope_remain_the_shared_strong_method(self):
        old,new = self_evidence_program(),selective_evidence_program()
        self.assertEqual(old.function_hash('improve'),new.function_hash('improve'))
        for text in ('scope_instruction','meta_policy_tests','previous_compact_edits',
                     '4 if assay else (8 if ctx["phase"] == "repair" else 12)'):
            self.assertIn(text,new.source)
        agent,env,model,rows = fixture(calls=2)
        agent.u = agent.seed = new
        result,_,_ = agent.invoke(new,'improve',agent.context(),'shared_archive_method')
        self.assertNotIn('error',result)
        self.assertEqual(env.post_plans,[rows[-1]['proposal']['changes']])
        self.assertEqual(result['proposal']['changes'],[])
        self.assertEqual(model.calls,2)

    def test_staged_schema_message_and_abstention_reason_do_not_rewrite_evidence(self):
        api = StagedAPI()
        api.draft = {'patch':None,'test':None,'reason':'No supported independent challenger after acquisition'}
        result = staged_run(api)
        self.assertIsNone(result['patch'])
        self.assertEqual(result['reason'],api.draft['reason'])
        self.assertIn('citations MUST be a nonempty JSON list of objects',api.asks[1][0])
        self.assertIn('Never emit string citations',api.asks[1][0])
        bad = StagedAPI(remaining=[])
        bad.draft['patch']['premises'][0]['citations'] = ['E3']
        self.assertEqual(staged_run(bad)['patch']['premises'][0]['citations'],['E3'])
        self.assertNotIn('test_source',bad.events)


if __name__=='__main__':
    unittest.main()

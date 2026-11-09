"""Offline mechanics of archive evidence and the actual v28 self-diagnosis path."""
import copy
import json
import unittest

from v28_rsi.core import digest, original
from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.program_agent import InvocationAPI, ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.self_evidence_program_seed import self_evidence_program


class ArchiveEnvironment:
    public_instructions = {'goal':'Resolve a residual public connection requirement'}

    def __init__(self):
        self.post_plans = []

    def replay_specification(self):
        schema = {'type':'object', 'properties':{}}
        return {'max_changes':3,
            'tools':[{'requestor':'user','name':name,'parameters':schema} for name in ('act_a','act_b')],
            'read_only_tools':[{'requestor':'user','name':'probe_extra','parameters':schema}]}

    def execute(self, changes=()):
        changes = list(changes)
        invalid = next((action for action in changes if action['name'] not in ('act_a','act_b')),None)
        executed = [] if invalid else changes
        state = ','.join(action['name'] for action in executed) or 'initial'
        return {'success':False, 'absolute_error':1,
                'errors':[{'name':invalid['name'],'error_type':'FixtureUnknownTool'}] if invalid else [],
                'interventions_executed':copy.deepcopy(executed),
                'tool_results':[{'mutating':True} for _ in executed],
                'public_diagnostics':{'default'+str(i):state if i==0 else 'unchanged' for i in range(6)}}

    def diagnose(self, name, arguments, requestor):
        return {'text':'initial','state':'fresh initial snapshot'}

    def diagnose_after(self, changes, name, arguments, requestor):
        self.post_plans.append(copy.deepcopy(changes))
        return {'text':self.execute(changes)['public_diagnostics']['default0'],
                'state':'after replayed intervention'}


class ScriptedProvider:
    def __init__(self, contrast=None):
        self.contrast = contrast
        self.calls = self.used_tokens = 0
        self.requests = []
        self.order = []
        self.self_decision = None
        self.edit_payload = None

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 100
        self.requests.append(copy.deepcopy(request))
        system = request['messages'][0]['content']
        payload = json.loads(request['messages'][1]['content'])
        if system == original.SYSTEM:
            self.order.append('self_diagnosis')
            card = payload['event_cards'][0]
            self.self_decision = {'agent':card['recorded_speaker'] or card['agent'], 'step':card['step'],
                'selected_candidate_id':card['id'],
                'selected_event':{'source_step':card['step'],'quote':'Repair proposal requires changes list'},
                'reason':'Engineering process hypothesis from the observed contract failure'}
            return copy.deepcopy(self.self_decision)
        if system.startswith('SCOPE OBJECTIVE:'):
            self.order.append('compact_edit')
            self.edit_payload = payload
            return {'defect':'Engineering fixture checks that self-diagnosis reached the edit request',
                    'expected_observation':'The next method carries the fixture marker; no task gain is claimed',
                    'edits':[{'old':'    action_test = {}',
                              'new':'    action_test = {"fixture_feedback_received":True}'}]}
        if system.startswith('Act as the repair Reader.'):
            return {'queries':[], 'contrast':copy.deepcopy(self.contrast)}
        if system.startswith('Act as the Repairer.'):
            return {'candidates':[]}
        raise AssertionError('Unexpected model stage in an offline fixture')


def trial(env, plan):
    key = {'changes':copy.deepcopy(plan)}
    return {'phase':'repair', 'proposal':key, 'outcome':env.execute(plan),
            'proposal_id':digest({'snapshot':'original_environment','proposal':key})}


def fixture(*, calls=4, replays=6, requested=None):
    env = ArchiveEnvironment()
    plan_a = [{'requestor':'user','name':'act_a','arguments':{}}]
    plan_b = [{'requestor':'user','name':'act_b','arguments':{}}]
    rows = [trial(env,[]), trial(env,plan_a), trial(env,plan_b)]
    contrast = {'query':{'requestor':'user','name':'probe_extra','arguments':{}},
                'hypothesis':'An archived partial plan changes the residual public connection state',
                'expected_difference':'The observed extra sensor differs from the original snapshot'}
    if requested is not None:
        contrast['proposal_id'] = rows[1]['proposal_id'] if requested=='older' else requested
    model = ScriptedProvider(contrast)
    agent = ProgramAgent(model, phase='repair', env=env, max_calls=calls, max_replays=replays,
        max_queries=2, host_paired_revisions=True, frontier_repair=True,
        evidence_feedback=True, contrastive_repair=True)
    agent.seed = agent.u = self_evidence_program()
    agent.trials = copy.deepcopy(rows)
    agent.records = [{'stage':'method_checkpoint','best_error_before':1,'best_error_after':1},
                     {'stage':'method_checkpoint','best_error_before':1,'best_error_after':1}]
    return agent, env, model, rows


def prepare_real_failure(agent):
    bad_source = '''def improve(ctx, api):
    return {"changes":None}

def revise(ctx, api):
    return {"source":None}
'''
    result,_,_ = agent.invoke(ImprovementProgram(bad_source), 'improve', agent.context(), 'observed_bad_fixture')
    assert result.get('error')
    # Use an actual recorded invocation failure, not an invented process cause.
    error = next(r for r in reversed(agent.records) if r.get('stage')=='program_execution' and r.get('error'))
    event = {'stage':'program_execution_failure', 'error':error['error'],
             'function':error['function'], 'executed_source':bad_source}
    InvocationAPI(agent,agent.u,'observed_frontier',context=agent.context()).frontier(1)
    context = agent.context()
    context['process_summary']['self_process_events'] = [event]
    return context


class SelfEvidenceProgramTests(unittest.TestCase):
    def test_empty_incumbent_does_not_hide_clean_same_score_archive_evidence(self):
        agent, env, model, rows = fixture(calls=2)
        before = copy.deepcopy(agent.incumbent)
        result,_,_ = agent.invoke(agent.u,'improve',agent.context(),'archive_evidence')
        self.assertNotIn('error',result)
        contrasts = [r for r in agent.records if r.get('stage')=='action_contrast']
        self.assertEqual(len(contrasts),1)
        self.assertEqual(contrasts[0]['plan'],rows[-1]['proposal']['changes'])
        self.assertEqual(contrasts[0]['receipt']['goal_deficit_reduction'],0)
        self.assertEqual(env.post_plans,[rows[-1]['proposal']['changes']])
        self.assertEqual(result['proposal']['changes'],[])
        self.assertFalse(result['outcome']['success'])
        self.assertEqual(agent.incumbent,before)
        self.assertEqual((agent.calls,model.calls),(2,2))
        reader = json.loads(model.requests[0]['messages'][1]['content'])
        self.assertEqual(reader['incumbent']['proposal']['changes'],[])
        repairer = json.loads(model.requests[-1]['messages'][1]['content'])
        self.assertEqual(repairer['sensor_contrast']['after']['text'],'act_b')

    def test_sensor_can_select_a_real_older_trial_and_rejects_an_unknown_id(self):
        for requested,expected in (('older','act_a'),('not-an-observed-proposal',None)):
            with self.subTest(requested=requested):
                agent,env,model,rows = fixture(calls=2,requested=requested)
                result,_,_ = agent.invoke(agent.u,'improve',agent.context(),'selected_archive')
                self.assertNotIn('error',result)
                self.assertEqual([plan[0]['name'] for plan in env.post_plans],[] if expected is None else [expected])
                self.assertEqual(result['proposal']['changes'],[])

    def test_dirty_nonempty_incumbent_does_not_hide_clean_archive_sensor_target(self):
        agent,env,model,rows = fixture(calls=2)
        dirty = trial(env,[{'requestor':'user','name':'not_an_exposed_tool','arguments':{}}])
        self.assertTrue(dirty['outcome']['errors'])
        self.assertEqual(dirty['outcome']['interventions_executed'],[])
        agent.incumbent = copy.deepcopy(dirty)
        agent.trials.append(copy.deepcopy(dirty))
        before = copy.deepcopy(agent.incumbent)
        result,_,_ = agent.invoke(agent.u,'improve',agent.context(),'dirty_archive_fallback')
        self.assertNotIn('error',result)
        self.assertEqual(env.post_plans,[rows[-1]['proposal']['changes']])
        self.assertEqual(agent.incumbent,before)
        self.assertEqual(result['proposal'],dirty['proposal'])
        self.assertFalse(result['outcome']['success'])
        repairer = json.loads(model.requests[-1]['messages'][1]['content'])
        self.assertEqual(repairer['sensor_contrast']['intervention'],rows[-1]['proposal']['changes'])
        self.assertEqual(repairer['sensor_contrast']['after']['text'],'act_b')
        self.assertEqual((agent.calls,model.calls),(2,2))

    def test_real_v28_self_diagnosis_precedes_edit_and_is_charged_and_forwarded(self):
        agent,env,model,_ = fixture(calls=4)
        context = prepare_real_failure(agent)
        context['revision_assay'] = True
        result,_,_ = agent.invoke(agent.u,'revise',context,'self_revision')
        self.assertNotIn('error',result)
        self.assertIsInstance(result.get('source'),str)
        self.assertEqual(model.order,['self_diagnosis','compact_edit'])
        self.assertEqual((agent.calls,model.calls,agent.logical_tokens),(2,2,200))
        self.assertEqual(model.edit_payload['self_diagnosis'],model.self_decision)
        self.assertIn('Repair proposal requires changes list',json.dumps(model.requests[0]))
        self.assertEqual(ImprovementProgram(result['source']).function_hash('revise'),agent.u.function_hash('revise'))
        self.assertEqual(agent.incumbent['proposal']['changes'],[])

    def test_new_budget_gates_preserve_both_stages_and_the_later_continuation(self):
        for assay,calls,expected in ((True,3,0),(True,4,2),(False,7,0),(False,8,2)):
            with self.subTest(assay=assay,calls=calls):
                agent,_,model,_ = fixture(calls=calls,replays=24)
                context = prepare_real_failure(agent)
                context['revision_assay'] = assay
                result,_,_ = agent.invoke(agent.u,'revise',context,'budget_revision')
                self.assertEqual(model.calls,expected)
                if expected==0:self.assertTrue(result.get('deferred'))

    def test_profile_is_separate_and_retains_three_replays_after_frontier(self):
        old,new = evidence_program(),self_evidence_program()
        self.assertNotEqual(old.hash,new.hash)
        self.assertIn('api.budget()["replays"]-2',old.source)
        self.assertIn('api.budget()["replays"]-3',new.source)
        self.assertIn('scope_instruction',new.source)
        self.assertIn('recent_invalid_proposals',new.source)
        self.assertEqual(new.source.count('diagnosis = improve(own,api)'),1)


if __name__=='__main__':
    unittest.main()

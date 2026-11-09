"""Synthetic sensor mechanics only: no external model or benchmark result."""
import copy
import json
import unittest

from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.program_agent import ProgramAgent


class SensorEnvironment:
    public_instructions = {'goal':'Resolve the remaining public connectivity requirement'}

    def __init__(self, *, fail_baseline=False):
        self.baseline_queries = []
        self.post_queries = []
        self.fail_baseline = fail_baseline

    def replay_specification(self):
        return {'max_changes':3, 'tools':[], 'read_only_tools':[
            {'requestor':'user', 'name':name, 'parameters':{'type':'object', 'properties':{}}}
            for name in ('inspect_residual', 'inspect_other', 'default0')]}

    def execute(self, changes=()):
        changes = list(changes)
        return {'success':False, 'absolute_error':1 if changes else 2,
                'interventions_executed':copy.deepcopy(changes), 'errors':[],
                'tool_results':[{'mutating':True} for _ in changes],
                'public_diagnostics':{'default'+str(i):'known' for i in range(6)}}

    def diagnose(self, name, arguments, requestor):
        self.baseline_queries.append((name,copy.deepcopy(arguments),requestor))
        if self.fail_baseline:
            raise ValueError('Synthetic unavailable sensor')
        return {'text':name+':before', 'state':'fresh initial snapshot'}

    def diagnose_after(self, changes, name, arguments, requestor):
        self.post_queries.append((copy.deepcopy(changes),name,copy.deepcopy(arguments),requestor))
        self.execute(changes)
        return {'text':name+':after', 'state':'after replayed intervention'}


class ScriptedReaderRepairer:
    def __init__(self, contrast):
        self.contrast = contrast
        self.calls = self.used_tokens = 0
        self.requests = []

    def generate(self, request):
        self.calls += 1
        self.requests.append(copy.deepcopy(request))
        system = request['messages'][0]['content']
        if system.startswith('Act as the repair Reader.'):
            return {'queries':[], 'questions':[], 'contrast':copy.deepcopy(self.contrast)}
        if system.startswith('Act as the Repairer.'):
            return {'candidates':[]}
        raise AssertionError('An unexpected extra model stage was requested')


def sensor_test(name='inspect_residual'):
    return {'query':{'requestor':'user', 'name':name, 'arguments':{}},
            'hypothesis':'The known partial plan changes a state relevant to the remaining public connectivity requirement',
            'expected_difference':'The chosen residual sensor reports a different observed state after that exact plan'}


def fixture(contrast, *, replays=3, queries=2, cached=False, clean=True, fail_baseline=False):
    env = SensorEnvironment(fail_baseline=fail_baseline)
    plan = [{'requestor':'user', 'name':'fixture_partial_action', 'arguments':{}}]
    outcome = env.execute(plan)
    if not clean:
        outcome['interventions_executed'] = []
    model = ScriptedReaderRepairer(contrast)
    agent = ProgramAgent(model, phase='repair', env=env, initial={'changes':plan,'outcome':outcome},
        contrastive_repair=True, frontier_repair=True, host_paired_revisions=True,
        evidence_feedback=True, max_calls=2, max_replays=replays, max_queries=queries)
    agent.u = agent.seed = evidence_program()
    agent.trials = [copy.deepcopy(agent.incumbent)]
    if cached:
        agent.records.append({'stage':'read_only_tool_observation', 'query':copy.deepcopy(contrast['query']),
            'observation':{'text':contrast['query']['name']+':before', 'state':'fresh initial snapshot'}})
    return agent, env, model, plan


def execute(agent):
    receipt, _, _ = agent.invoke(agent.u, 'improve', agent.context(), 'offline_sensor_test')
    if receipt.get('error'):
        raise AssertionError(receipt['error'])
    return receipt


def repairer_payload(model):
    return json.loads(model.requests[-1]['messages'][1]['content'])


class EvidenceSensorQueryTests(unittest.TestCase):
    def test_reader_selected_sensor_reaches_repairer_with_normal_charges(self):
        for name in ('inspect_residual', 'inspect_other'):
            with self.subTest(name=name):
                agent, env, model, plan = fixture(sensor_test(name))
                execute(agent)
                self.assertEqual((agent.calls,model.calls), (2,2))
                self.assertEqual((agent.replays,agent.diagnostic_queries), (1,2))
                self.assertEqual(len(env.post_queries), 1)
                self.assertEqual(env.post_queries[0], (plan,name,{},'user'))
                contrast = repairer_payload(model)['sensor_contrast']
                self.assertEqual(contrast['before']['text'], name+':before')
                self.assertEqual(contrast['after']['text'], name+':after')
                self.assertEqual(contrast['intervention'], plan)

    def test_existing_baseline_is_reused_but_post_query_pays_its_quota(self):
        agent, env, model, _ = fixture(sensor_test(), cached=True)
        execute(agent)
        self.assertEqual(env.baseline_queries, [])
        self.assertEqual(len(env.post_queries), 1)
        self.assertEqual((agent.replays,agent.diagnostic_queries,model.calls), (1,1,2))
        self.assertIn('after', repairer_payload(model)['sensor_contrast'])

    def test_defaults_unknown_tools_and_insufficient_budget_skip_the_probe(self):
        for contrast, replays, queries in ((sensor_test('default0'),3,2),
                (sensor_test('unexposed_sensor'),3,2), (sensor_test(),2,2), (sensor_test(),3,1), (None,3,2)):
            with self.subTest(contrast=contrast,replays=replays,queries=queries):
                agent, env, model, _ = fixture(contrast,replays=replays,queries=queries)
                execute(agent)
                self.assertEqual(env.baseline_queries, [])
                self.assertEqual(env.post_queries, [])
                self.assertEqual((agent.replays,agent.diagnostic_queries,model.calls), (0,0,2))
                self.assertEqual(repairer_payload(model)['sensor_contrast'], {})

    def test_incomplete_plan_is_not_used_as_a_clean_sensor_intervention(self):
        agent, env, model, _ = fixture(sensor_test(), clean=False)
        execute(agent)
        self.assertEqual(env.post_queries, [])
        self.assertEqual(repairer_payload(model)['sensor_contrast'], {})
        self.assertEqual(model.calls, 2)

    def test_failed_baseline_is_reported_without_running_a_post_query(self):
        agent, env, model, _ = fixture(sensor_test(), fail_baseline=True)
        execute(agent)
        self.assertEqual(env.post_queries, [])
        self.assertEqual((agent.replays,agent.diagnostic_queries,model.calls), (0,1,2))
        self.assertIn('query_error',repairer_payload(model)['sensor_contrast']['before'])

    def test_compiled_source_keeps_existing_gates_feedback_and_scope(self):
        source = evidence_program().source
        for text in ('frontier_attempts', 'scope_instruction', 'previous_compact_edits',
                     'recent_invalid_proposals', 'sensor_changes.without/with',
                     '"observations":ctx.get("observations",[])[-8:]',
                     'predictions[0] must follow from current_decision.reason and selected_event',
                     'contrast:{query:{requestor,name,arguments},hypothesis:string,expected_difference:string}'):
            self.assertIn(text, source)
        self.assertEqual(source.count('sensor_contrast = {}'), 1)
        self.assertEqual(source.count('api.diagnose_after(sensor_query'), 1)


if __name__ == '__main__':
    unittest.main()

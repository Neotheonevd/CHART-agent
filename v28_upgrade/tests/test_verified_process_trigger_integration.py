"""Selective process investigation through real run/invoke/accounting paths.

All model responses and environment effects here are synthetic engineering
fixtures. No network, benchmark labels, or empirical RSI claims are involved.
"""
import copy
import json
import unittest

from v28_rsi.program_agent import InvocationAPI, ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


class UnknownResult(RuntimeError):
    """Synthetic uncertain transport outcome with the provider's blocking flag."""


def action(name):
    return {'requestor': 'user', 'name': name, 'arguments': {}}


class Environment:
    public_instructions = {'task': 'Synthetic fixture: execute repair to satisfy the public goal.'}

    def __init__(self):
        self.stats = {'replays': 0, 'diagnostic_tool_calls': 0, 'mutating_tool_calls': 0}

    def replay_specification(self):
        return {'max_changes': 4, 'tools': [], 'read_only_tools': [
            {'requestor': 'user', 'name': 'inspect', 'description': 'Read the original fixture marker.'}]}

    def execute(self, changes=()):
        changes = copy.deepcopy(list(changes))
        names = {item['name'] for item in changes}
        self.stats['replays'] += 1
        self.stats['mutating_tool_calls'] += len(changes)
        return {'success': 'repair' in names, 'absolute_error': int('repair' not in names), 'errors': [],
                'interventions_executed': changes, 'tool_results': [{'mutating': True} for _ in changes],
                'public_diagnostics': {'state': 'on' if 'state_only' in names else 'off',
                                       'marker': 'on' if 'marker' in names else 'off'}}

    def diagnose(self, name, arguments, requestor):
        if name != 'inspect':
            raise ValueError('Unknown synthetic query')
        self.stats['diagnostic_tool_calls'] += 1
        return {'observed_marker': 'original snapshot'}


class Provider:
    blocked_unknown = False

    def __init__(self, responses):
        self.responses = {name: list(values) for name, values in responses.items()}
        self.requests = []
        self.calls = 0
        self.used_tokens = 0

    def generate(self, request):
        tag = request['messages'][0]['content'].split('\n', 1)[0]
        if not self.responses.get(tag):
            raise AssertionError('Unexpected or repeated synthetic request: ' + tag)
        response = self.responses[tag].pop(0)
        self.requests.append(copy.deepcopy(request))
        self.calls += 1
        if isinstance(response, UnknownResult):
            self.blocked_unknown = True
            raise response
        self.used_tokens += 10
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response)


TASK = '''def improve(ctx, api):
    reply = api.ask("TASK", {"requirements":ctx["task_input"]["public_requirements"]})
    if reply.get("observe"):
        api.diagnose({"requestor":"user","name":"inspect","arguments":{}})
    return {"changes":reply["changes"]}
'''
RESILIENT_TASK = '''def improve(ctx, api):
    reply = api.ask("TASK", {"requirements":ctx["task_input"]["public_requirements"]})
    if reply.get("output_error"):
        return {"changes":[]}
    return {"changes":reply["changes"]}
'''


def program(*, task=TASK, defer_until_two_checkpoints=False):
    delay = '''    if ctx["process_summary"]["revision_evidence"]["completed_checkpoints"] < 2:
        return {"source":None,"deferred":True}
''' if defer_until_two_checkpoints else ''
    return ImprovementProgram(task + '''
def revise(ctx, api):
    events = ctx["process_summary"]["revision_evidence"].get("eligible_process_defects",[])
    if not events:
        return {"source":None,"deferred":True}
''' + delay + '''    return api.ask("INVESTIGATE", {"events":events,"current_source":ctx["source"]})
''')


class VerifiedProcessTriggerIntegrationTests(unittest.TestCase):
    def agent(self, executable, responses, *, rounds=6, calls=20, verified=True, arm='recursive', host_paired=True):
        provider = Provider(responses)
        agent = ProgramAgent(provider, phase='repair', arm=arm, env=Environment(),
                             evidence_feedback=True, host_paired_revisions=host_paired, self_process_feedback=True,
                             verified_process_trigger=verified, revision_on_entry=True,
                             max_calls=calls, max_replays=30, max_queries=8, max_rounds=rounds,
                             max_neutral_parents=0, assay_after_success=False)
        agent.seed = agent.u = executable
        agent.programs = {executable.hash: executable.source}
        return agent

    def investigations(self, agent):
        return [request for request in agent.provider.requests
                if request['messages'][0]['content'].startswith('INVESTIGATE\n')]

    def eligible(self, agent):
        return agent.context()['process_summary']['revision_evidence']['eligible_process_defects']

    def test_current_keyerror_is_investigated_once_and_old_event_does_not_retrigger_after_success(self):
        executable = program()
        agent = self.agent(executable, {'TASK': [{}, {'changes': [action('repair')], 'observe': True}],
                                        'INVESTIGATE': [{'source': None, 'deferred': True}]})
        result = agent.run()
        self.assertTrue(result['best']['outcome']['success'])
        self.assertEqual(len(self.investigations(agent)), 1)
        self.assertEqual(len(agent.investigated_process_events), 1)
        request = json.loads(self.investigations(agent)[0]['messages'][1]['content'])
        event = request['events'][0]
        self.assertEqual(event['kind'], 'actual_current_execution_error')
        self.assertEqual(event['function_hash'], executable.function_hash('improve'))
        index = event['record_indices'][0]
        self.assertEqual(agent.records[index]['error_type'], 'KeyError')
        self.assertEqual(agent.records[index]['function_hash'], executable.function_hash('improve'))
        self.assertIn((event['kind'], tuple(event['record_indices']), event['function_hash']), agent.investigated_process_events)
        self.assertEqual(self.eligible(agent), [])
        checkpoints = [(i, row) for i, row in enumerate(agent.records) if row.get('stage') == 'method_checkpoint']
        self.assertEqual(len(checkpoints), 2)
        for checkpoint_index, checkpoint in checkpoints:
            start = max(i for i, row in enumerate(agent.records[:checkpoint_index])
                        if row.get('stage') == 'program_execution' and row.get('mode') == 'live_improvement')
            records = agent.records[start:checkpoint_index]
            self.assertEqual(checkpoint['mode'], 'live_improvement')
            self.assertEqual(checkpoint['improve_function_hash'], executable.function_hash('improve'))
            self.assertEqual(checkpoint['fresh_task_evaluations'], sum(row.get('stage') == 'actual_evaluation' for row in records))
            self.assertEqual(checkpoint['new_diagnostic_queries'], sum(row.get('stage') in
                             {'read_only_tool_observation', 'post_intervention_observation'} for row in records))
            self.assertEqual(checkpoint['model_calls'], sum('request' in row for row in records))
            self.assertFalse(checkpoint['budget_exhausted'])
        self.assertEqual(checkpoints[0][1]['fresh_task_evaluations'], 0)
        self.assertEqual(checkpoints[1][1]['fresh_task_evaluations'], 1)
        self.assertEqual(checkpoints[1][1]['new_diagnostic_queries'], 1)

    def test_new_error_record_index_can_trigger_a_second_paid_investigation(self):
        executable = program()
        agent = self.agent(executable, {'TASK': [{}, {'changes': []}, {}, {'changes': [action('repair')]}],
                                        'INVESTIGATE': [{'source': None}, {'source': None}]})
        agent.run()
        requests = self.investigations(agent)
        self.assertEqual(len(requests), 2)
        events = [json.loads(request['messages'][1]['content'])['events'][0] for request in requests]
        self.assertNotEqual(events[0]['record_indices'], events[1]['record_indices'])
        self.assertEqual(events[0]['function_hash'], events[1]['function_hash'])
        self.assertEqual(len(agent.investigated_process_events), 2)
        self.assertTrue(agent.incumbent['outcome']['success'])
        self.assertEqual(self.eligible(agent), [])

    def test_zero_call_deferral_does_not_consume_the_event_before_paid_investigation(self):
        executable = program(defer_until_two_checkpoints=True)
        agent = self.agent(executable, {'TASK': [{}, {'changes': []}, {'changes': [action('repair')]}],
                                        'INVESTIGATE': [{'source': None}]})
        agent.run()
        completions = [row for row in agent.records if row.get('stage') == 'program_completed'
                       and row.get('mode') == 'live_self_revision']
        self.assertEqual([row['model_calls'] for row in completions], [0, 1])
        revisions = [row for row in agent.records if row.get('stage') == 'program_execution'
                     and row.get('mode') == 'live_self_revision']
        evidence = [row['context']['process_summary']['revision_evidence']['eligible_process_defects'] for row in revisions]
        self.assertEqual(evidence[0][0]['record_indices'], evidence[1][0]['record_indices'])
        self.assertEqual(len(self.investigations(agent)), 1)
        self.assertEqual(len(agent.investigated_process_events), 1)

    def test_healthy_fresh_observations_without_defect_events_pay_no_editor_calls(self):
        executable = program()
        agent = self.agent(executable, {'TASK': [{'changes': [action('state_only')]},
                                                {'changes': [action('marker')]},
                                                {'changes': [action('state_only'), action('marker')]}]}, rounds=3)
        agent.run()
        self.assertEqual(self.investigations(agent), [])
        self.assertEqual(agent.calls, 3)
        self.assertEqual(agent.investigated_process_events, set())
        self.assertEqual(self.eligible(agent), [])
        checkpoints = [row for row in agent.records if row.get('stage') == 'method_checkpoint']
        self.assertEqual([row['fresh_task_evaluations'] for row in checkpoints], [1, 1, 1])
        self.assertTrue(all(row['best_error_after'] == 1 for row in checkpoints))

    def test_completed_json_failure_has_actual_active_hash_only_in_verified_profile(self):
        executable = program(task=RESILIENT_TASK)
        for verified in (True, False):
            with self.subTest(verified=verified):
                malformed = json.JSONDecodeError('Expecting a JSON object', 'bad', 0)
                agent = self.agent(executable, {'TASK': [malformed]}, verified=verified)
                receipt, _, _ = agent.invoke(executable, 'improve', agent.context(), 'fixture_completed_bad_json')
                self.assertNotIn('error', receipt)
                records = [row for row in agent.records if row.get('stage') == 'program_output_contract_failure']
                self.assertEqual(len(records), int(verified))
                if verified:
                    self.assertEqual(records[0]['function_hash'], executable.function_hash('improve'))
                    self.assertEqual(records[0]['function'], 'improve')
                    events = self.eligible(agent)
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0]['kind'], 'actual_current_output_contract_error')
                    self.assertEqual(events[0]['function_hash'], executable.function_hash('improve'))

    def test_unknown_network_and_actual_resource_stop_do_not_become_process_faults(self):
        executable = program(task=RESILIENT_TASK)
        for exception in (UnknownResult('Prior UNKNOWN request, no retry'), ConnectionError('connection reset'),
                          ValueError('HTTP 503 response')):
            with self.subTest(error=type(exception).__name__):
                agent = self.agent(executable, {'TASK': [exception]})
                if isinstance(exception, UnknownResult):
                    with self.assertRaises(UnknownResult):
                        agent.invoke(executable, 'improve', agent.context(), 'fixture_unknown')
                else:
                    agent.invoke(executable, 'improve', agent.context(), 'fixture_transport')
                self.assertEqual(self.eligible(agent), [])
                self.assertEqual(agent.investigated_process_events, set())
        stopped = self.agent(executable, {}, calls=0)
        receipt, _, _ = stopped.invoke(executable, 'improve', stopped.context(), 'fixture_resource_ceiling')
        self.assertEqual(receipt['error']['type'], 'ResourceLimit')
        self.assertEqual(stopped.provider.calls, 0)
        self.assertEqual(self.eligible(stopped), [])

    def test_generated_program_contract_failure_binds_actual_revise_executor(self):
        executable = program()
        agent = self.agent(executable, {'TASK': [{}, {'changes': [action('repair')]}],
                                        'INVESTIGATE': [{'source': 'not a bounded improvement program'}]})
        agent.run()
        errors = [(i, row) for i, row in enumerate(agent.records) if row.get('stage') == 'program_contract_failure']
        self.assertEqual(len(errors), 1)
        index, error = errors[0]
        self.assertEqual(error['function'], 'revise')
        self.assertEqual(error['function_hash'], executable.function_hash('revise'))
        events = self.eligible(agent)
        self.assertTrue(any(event['kind'] == 'actual_current_generated_program_contract_error'
                            and event['record_indices'] == [index]
                            and event['function_hash'] == executable.function_hash('revise') for event in events))

    def test_fixed_meta_error_is_bound_to_seed_executor_with_the_active_task_hash(self):
        seed = program()
        active = ImprovementProgram(TASK.replace('return {"changes":reply["changes"]}',
                                               'proposal = {"changes":reply["changes"]}\n    return proposal') + '''
def revise(ctx, api):
    return {"source":None,"deferred":True}
''')
        self.assertNotEqual(active.function_hash('improve'), seed.function_hash('improve'))
        self.assertNotEqual(active.function_hash('revise'), seed.function_hash('revise'))
        agent = self.agent(seed, {'TASK': [{}, {'changes': [action('repair')]}],
                                 'INVESTIGATE': [{'source': 'invalid generated source'}]}, arm='fixed_meta')
        agent.u = active
        agent.programs[active.hash] = active.source
        agent.run()
        investigation = json.loads(self.investigations(agent)[0]['messages'][1]['content'])
        self.assertEqual(investigation['events'][0]['function_hash'], active.function_hash('improve'))
        revision = [row for row in agent.records if row.get('stage') == 'program_execution'
                    and row.get('mode') == 'live_self_revision'][0]
        self.assertEqual(revision['program_hash'], seed.hash)
        errors = [row for row in agent.records if row.get('stage') == 'program_contract_failure']
        self.assertEqual(errors[0]['function_hash'], seed.function_hash('revise'))
        generated = [event for event in self.eligible(agent)
                     if event['kind'] == 'actual_current_generated_program_contract_error']
        self.assertEqual(len(generated), 1)
        self.assertEqual(generated[0]['function_hash'], seed.function_hash('revise'))

    def test_consumed_online_fault_is_shared_only_as_a_frozen_matched_validation_specimen(self):
        parent = program()
        successor = ImprovementProgram(TASK + '''
def revise(ctx, api):
    events = ctx["process_summary"]["revision_evidence"].get("eligible_process_defects",[])
    if not events:
        return {"source":None,"deferred":True}
    return api.ask("NEW_ASSAY", {"events":events,"current_source":ctx["source"]})
''')
        self.assertEqual(parent.function_hash('improve'), successor.function_hash('improve'))
        self.assertNotEqual(parent.function_hash('revise'), successor.function_hash('revise'))
        agent = self.agent(parent, {
            'TASK': [{}, {'changes': [action('state_only')]}, {'changes': [action('repair')]}],
            'INVESTIGATE': [{'source': successor.source}, {'source': None, 'deferred': True}],
            'NEW_ASSAY': [{'source': None, 'deferred': True}]}, rounds=1)
        agent.run()  # Produce a genuine current-method KeyError before freezing it.
        original_events = copy.deepcopy(self.eligible(agent))
        self.assertEqual(len(original_events), 1)
        original_index = original_events[0]['record_indices'][0]
        original_record = copy.deepcopy(agent.records[original_index])
        self.assertEqual(agent.investigated_process_events, set())
        result = agent.run()  # Paid online generation, then matched old/new validation.
        self.assertTrue(result['best']['outcome']['success'])
        self.assertEqual(len(agent.meta_probes), 1)
        probe = agent.meta_probes[0]
        self.assertEqual(probe['frozen_trigger_events_reused'], original_events)
        for label in ('old', 'new'):
            self.assertEqual(probe['branches'][label]['model_calls'], 2)
            execution = next(row for row in agent.records if row.get('stage') == 'program_execution'
                             and row.get('mode') == 'continuation_' + label + '_meta')
            summary = execution['context']['process_summary']
            self.assertEqual(summary['revision_evidence']['eligible_process_defects'], original_events)
            packet = next(event for event in summary['self_process_events']
                          if event.get('stage') == 'current_public_probe_inputs')
            self.assertEqual(packet['eligible_process_investigations'], original_events)
            self.assertIn('not a new online fault', packet['trigger_scope'])
        self.assertEqual(agent.records[original_index], original_record)
        self.assertEqual(len(agent.investigated_process_events), 1)
        investigations = [row for row in agent.records if row.get('stage') == 'process_defect_investigation']
        self.assertEqual(len(investigations), 1)
        self.assertEqual(investigations[0]['events'], original_events)
        online = [row for row in agent.records if row.get('stage') == 'program_completed'
                  and row.get('mode') == 'live_self_revision']
        self.assertEqual([row['model_calls'] for row in online], [1])
        self.assertEqual(self.eligible(agent), [])
        paid_before = agent.provider.calls
        agent.run()  # A terminal result must not reopen the consumed online event.
        self.assertEqual(agent.provider.calls, paid_before)
        self.assertFalse(probe['new_meta_measured_gain'])

    def test_generator_selftest_success_is_retained_before_any_followup_assay_or_admission(self):
        generator = ImprovementProgram(TASK + '''
def revise(ctx, api):
    if not any(event.get("error") for event in ctx.get("trajectory",[])):
        return {"source":None,"deferred":True}
    candidate = api.ask("SELFTEST_GENERATOR", {"source":ctx["source"]})
    api.test_program(candidate["source"])
    return candidate
''')
        child = ImprovementProgram('''def improve(ctx, api):
    return api.ask("SELFTEST_TASK", {"requirements":ctx["task_input"]["public_requirements"]})
def revise(ctx, api):
    return {"source":None}
''')
        # Explicit program self-tests are the public non-host-scheduled mode;
        # matched scheduling deliberately forbids double execution via this API.
        agent = self.agent(generator, {'TASK': [{}],
                                       'SELFTEST_GENERATOR': [{'source': child.source}],
                                       'SELFTEST_TASK': [{'changes': [action('repair')]}]}, host_paired=False)
        result = agent.run()
        self.assertTrue(result['best']['outcome']['success'])
        self.assertEqual(result['best']['proposal']['changes'], [action('repair')])
        self.assertEqual(agent.calls, 3)
        self.assertEqual([request['messages'][0]['content'].split('\n', 1)[0]
                          for request in agent.provider.requests], ['TASK', 'SELFTEST_GENERATOR', 'SELFTEST_TASK'])
        selftests = [row for row in agent.records if row.get('stage') == 'program_self_test_outcome']
        self.assertEqual(len(selftests), 1)
        self.assertTrue(selftests[0]['receipt']['outcome']['success'])
        self.assertEqual(selftests[0]['tested_program_hash'], child.hash)
        self.assertEqual(agent.meta_probes, [])
        self.assertEqual(agent.updates, [])
        self.assertEqual(agent.adopted, [])
        self.assertEqual(agent.activated, [])
        self.assertEqual(agent.u.hash, generator.hash)
        self.assertFalse(any(row.get('stage') == 'program_execution'
                             and (row.get('mode', '').startswith('continuation_')
                                  or row.get('mode') in {'old_U_probe', 'new_U_probe'}) for row in agent.records))
        self.assertTrue(any(trial.get('origin') == 'validated_search_discovery'
                            and trial['outcome'].get('success') for trial in agent.trials))

    def test_named_ranks_and_source_contract_match_real_protected_ascending_quality(self):
        executable = program()
        agent = self.agent(executable, {})
        api = InvocationAPI(agent, executable, 'fixture_ranking', context=agent.context(), function='improve')
        initial = copy.deepcopy(agent.incumbent)
        same_goal = api.evaluate({'changes': [action('state_only')]})
        success = api.evaluate({'changes': [action('repair')]})
        self.assertFalse(agent.commit(same_goal))
        self.assertTrue(agent.commit(success))
        selections = [row for row in agent.records if row.get('stage') == 'output_selection']
        self.assertEqual(len(selections), 2)
        for event, previous, candidate in ((selections[0], initial, same_goal), (selections[1], initial, success)):
            self.assertEqual(event['old_quality'], list(agent.quality(previous)))
            self.assertEqual(event['candidate_quality'], list(agent.quality(candidate)))
            self.assertEqual(event['old_rank_named'], dict(zip(('failure_flag', 'aggregate_error', 'action_count'), agent.quality(previous))))
            self.assertEqual(event['candidate_rank_named'], dict(zip(('failure_flag', 'aggregate_error', 'action_count'), agent.quality(candidate))))
            self.assertEqual(event['rank_order'], 'lexicographic ascending; smaller is better')
            self.assertEqual(event['retained_candidate'], agent.quality(candidate) < agent.quality(previous))
            self.assertEqual(len(event['rank_fields']), 3)
        contract = agent.context()['process_summary']['self_process_events'][0]['protected_output_rank_contract']
        self.assertEqual(contract['order'], 'lexicographic ascending; smaller is better')
        self.assertEqual(len(contract['fields']), 3)
        self.assertIn('0=verified success', contract['fields'][0])
        self.assertIn('only after the first two fields tie', contract['fields'][2])


if __name__ == '__main__':
    unittest.main()

"""Observed-process engineering contracts, with no network or benchmark data."""
import ast
import copy
import hashlib
import json
from types import SimpleNamespace
import unittest

from v28_rsi.program_agent import InvocationAPI, ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


def action(name):
    return {'requestor': 'user', 'name': name, 'arguments': {}}


class ProbeEnvironment:
    """A state-only flag is observable but does not satisfy the public goal."""
    public_instructions = {'task': 'Synthetic fixture: execute repair to meet the goal.',
                           'probe': {'requestor': 'user', 'name': 'inspect_flag', 'arguments': {}}}

    def __init__(self):
        self.stats = {'replays': 0, 'mutating_tool_calls': 0, 'diagnostic_tool_calls': 0}

    def replay_specification(self):
        return {'max_changes': 4, 'tools': [], 'read_only_tools': [
            {'requestor': 'user', 'name': 'inspect_flag', 'description': 'Read the synthetic flag.'}]}

    def execute(self, changes=()):
        changes = copy.deepcopy(list(changes))
        names = {value['name'] for value in changes}
        self.stats['replays'] += 1
        self.stats['mutating_tool_calls'] += len(changes)
        deficit = int('repair' not in names)
        return {'success': deficit == 0, 'absolute_error': deficit, 'errors': [],
                'interventions_executed': changes, 'tool_results': [{'mutating': True} for _ in changes],
                'public_diagnostics': {'flag': 'on' if 'state_only' in names else 'off',
                                       'goal': 'met' if deficit == 0 else 'unmet'}}

    def diagnose_after(self, actions, name, arguments, requestor):
        if name != 'inspect_flag':
            raise ValueError('Unknown public fixture query')
        self.stats['diagnostic_tool_calls'] += 1
        return {'flag': 'on' if any(value['name'] == 'state_only' for value in actions) else 'off'}


class Provider:
    config = SimpleNamespace(max_total_tokens=5000)
    blocked_unknown = False

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = 0
        self.used_tokens = 0
        self.requests = []

    def prepare(self, request):
        return copy.deepcopy(request), 100

    def generate(self, request):
        tag = request['messages'][0]['content'].split('\n', 1)[0]
        if tag not in self.responses:
            raise AssertionError('Unexpected offline fixture request: ' + tag)
        self.calls += 1
        self.used_tokens += 100
        self.requests.append(copy.deepcopy(request))
        return copy.deepcopy(self.responses[tag])


PASSIVE = '''def improve(ctx, api):
    return ctx["incumbent"]["proposal"]
def revise(ctx, api):
    return {"source":None,"deferred":True}
'''
ACTIVE = '''def improve(ctx, api):
    trial = ctx["trials"][-1]
    receipt = api.evaluate(trial["proposal"])
    api.test_action(receipt["proposal"]["changes"],0)
    api.diagnose_after(ctx["task_input"]["public_requirements"]["probe"],receipt["proposal_id"])
    return receipt
def revise(ctx, api):
    return {"source":None,"deferred":True}
'''


def method(tag):
    return ImprovementProgram('''def improve(ctx, api):
    return ctx["incumbent"]["proposal"]
def revise(ctx, api):
    api.ask("TAG_SCAN", {"scope":ctx["allowed_edit_scope"]})
    api.ask("TAG_VALIDATE", {})
    return api.ask("TAG_EMIT", {"source":ctx["source"]})
'''.replace('TAG', tag))


class SelfProcessFeedbackTests(unittest.TestCase):
    def agent(self, *, profile=True, calls=20, provider=None):
        model = provider or Provider()
        agent = ProgramAgent(model, phase='repair', arm='recursive', env=ProbeEnvironment(),
                             evidence_feedback=True, self_process_feedback=profile,
                             contrastive_repair=True, host_paired_revisions=True,
                             max_calls=calls, max_replays=30, max_queries=8,
                             assay_after_success=False)
        agent.seed = agent.u = ImprovementProgram(PASSIVE)
        agent.programs = {agent.u.hash: agent.u.source}
        return agent

    def clean_archive(self, agent):
        api = InvocationAPI(agent, agent.u, 'fixture_archive', context=agent.context(), function='improve')
        receipt = api.evaluate({'changes': [action('state_only')]})
        agent.add_trial(receipt, agent.u.hash, 'fixture_real_replay')
        return receipt

    def test_same_goal_clean_state_change_is_archive_fact_not_output_gain(self):
        agent = self.agent()
        archive = self.clean_archive(agent)
        self.assertFalse(agent.commit(archive))
        self.assertEqual(agent.incumbent['proposal']['changes'], [])
        facts = agent.probe_accessibility()
        self.assertEqual(facts['incumbent_plan_length'], 0)
        self.assertEqual(facts['incumbent_goal_deficit'], 1)
        self.assertEqual(facts['clean_nonempty_trial_count'], 1)
        self.assertEqual(facts['clean_state_changed_trial_count'], 1)
        example = facts['recent_clean_trial_examples'][0]
        self.assertEqual(example['actions'], [action('state_only')])
        self.assertEqual(example['goal_deficit'], facts['incumbent_goal_deficit'])
        self.assertEqual(example['sensor_changes_from_initial'], {'flag': {'initial': 'off', 'observed': 'on'}})
        self.assertIn('neither effective components nor failure causes are assumed', facts['scope'])
        selection = [row for row in agent.records if row.get('stage') == 'output_selection'][-1]
        self.assertEqual(selection['old_quality'], [True, 1, 0])
        self.assertEqual(selection['candidate_quality'], [True, 1, 1])
        self.assertFalse(selection['retained_candidate'])
        self.assertEqual(selection['resulting_incumbent_plan_length'], 0)

    def test_invocation_records_actual_action_and_post_query_counts_and_outcome(self):
        agent = self.agent()
        archive = self.clean_archive(agent)
        program = ImprovementProgram(ACTIVE)
        agent.u = program
        receipt, cost, _ = agent.invoke(program, 'improve', agent.context(), 'fixture_observed')
        self.assertNotIn('error', receipt)
        self.assertEqual(receipt['outcome'], archive['outcome'])
        self.assertEqual(cost['diagnostic_queries'], 1)
        self.assertEqual(cost['replays'], 2)
        self.assertEqual(cost['model_calls'], 0)
        observed = [row for row in agent.records if row.get('stage') == 'observed_method_invocation'][-1]
        self.assertEqual(observed['input']['incumbent_plan_length'], 0)
        self.assertEqual(observed['input']['clean_state_changed_trial_count'], 1)
        self.assertEqual(observed['action_contrasts_executed'], 1)
        self.assertEqual(observed['post_plan_queries_executed'], 1)
        self.assertEqual(observed['observed_outcome'], receipt['outcome'])
        self.assertIsNone(observed['error'])
        contrast = [row['receipt'] for row in agent.records if row.get('stage') == 'action_contrast'][-1]
        self.assertEqual(contrast['goal_deficit_reduction'], 0)
        self.assertEqual(contrast['sensor_changes']['flag'], {'without': 'off', 'with': 'on'})
        query = [row for row in agent.records if row.get('stage') == 'post_intervention_observation'][-1]
        self.assertEqual(query['observation'], {'flag': 'on'})
        self.assertFalse(agent.commit(receipt))
        self.assertEqual(agent.incumbent['proposal']['changes'], [])

    def test_context_keeps_three_actual_invocations_and_selections_with_eight_event_cap(self):
        agent = self.agent()
        self.clean_archive(agent)
        for index in range(6):
            receipt, _, _ = agent.invoke(agent.u, 'improve', agent.context(), 'fixture_' + str(index))
            agent.commit(receipt)
        events = agent.context()['process_summary']['self_process_events']
        self.assertEqual(len(events), 8)
        self.assertEqual(events[0]['stage'], 'current_task_method_source')
        self.assertIn('return ctx["incumbent"]["proposal"]', events[0]['source'])
        self.assertEqual(events[-1]['stage'], 'current_public_probe_inputs')
        self.assertEqual(events[-1]['clean_state_changed_trial_count'], 1)
        observed = [event for event in events if event['stage'] == 'observed_method_invocation']
        selections = [event for event in events if event['stage'] == 'output_selection']
        self.assertEqual([event['mode'] for event in observed], ['fixture_3', 'fixture_4', 'fixture_5'])
        self.assertEqual(len(selections), 3)
        self.assertTrue(all(not event['retained_candidate'] for event in selections))
        self.assertTrue(all(event['action_contrasts_executed'] == 0 and event['post_plan_queries_executed'] == 0
                            for event in observed))
        kept = set()
        for stage in ('observed_method_invocation', 'output_selection'):
            indices = [index for index, row in enumerate(agent.records) if row.get('stage') == stage]
            kept.update(indices[-3:])
        self.assertEqual(events[1:-1], [copy.deepcopy(agent.records[index]) for index in sorted(kept)])
        self.assertTrue(all('diagnosed_defect' not in event and 'recommended_fix' not in event for event in events))

    def test_default_profile_isolation_adds_no_self_process_events(self):
        agent = ProgramAgent(Provider(), phase='repair', env=ProbeEnvironment(), evidence_feedback=True)
        self.assertFalse(agent.self_process_feedback)
        archive = self.clean_archive(agent)
        agent.commit(archive)
        program = ImprovementProgram(PASSIVE)
        agent.invoke(program, 'improve', agent.context(), 'fixture_default')
        self.assertNotIn('self_process_events', agent.context()['process_summary'])
        self.assertFalse(any(row.get('stage') in {'observed_method_invocation', 'output_selection'}
                             for row in agent.records))

    def test_historical_invocations_bind_their_actual_function_source_not_current_guard(self):
        first = ImprovementProgram(PASSIVE.replace(
            '    return ctx["incumbent"]["proposal"]',
            '    if ctx["process_summary"].get("evaluated_trials",0) > 100:\n'
            '        return {"changes":[]}\n    return ctx["incumbent"]["proposal"]'))
        second = ImprovementProgram(PASSIVE.replace(
            '    return ctx["incumbent"]["proposal"]',
            '    if api.budget()["diagnostic_queries"] < 0:\n'
            '        return {"changes":[]}\n    return ctx["incumbent"]["proposal"]'))
        current = ImprovementProgram(PASSIVE.replace(
            '    return ctx["incumbent"]["proposal"]',
            '    if api.budget()["replays"] < 1:\n'
            '        return {"changes":[]}\n    return ctx["incumbent"]["proposal"]'))
        agent = self.agent()
        agent.u = current
        agent.programs = {current.hash: current.source}
        for index, historical in enumerate((first, second)):
            self.assertNotIn(historical.hash, agent.programs)
            receipt, _, _ = agent.invoke(historical, 'improve', agent.context(), 'history_' + str(index))
            self.assertNotIn('error', receipt)
            self.assertEqual(agent.programs[historical.hash], historical.source)
        events = agent.context()['process_summary']['self_process_events']
        self.assertLessEqual(len(events), 8)
        binding = events[0]
        self.assertEqual(binding['improve_function_hash'], current.function_hash('improve'))
        self.assertEqual(binding['source'], ast.get_source_segment(current.source, current.functions['improve']))
        history = binding['historical_method_sources']
        self.assertEqual(set(history), {first.function_hash('improve'), second.function_hash('improve')})
        for historical in (first, second):
            identity = historical.function_hash('improve')
            self.assertEqual(history[identity], ast.get_source_segment(historical.source, historical.functions['improve']))
            parsed = ast.parse(history[identity]).body[0]
            actual_hash = hashlib.sha256(ast.dump(parsed, include_attributes=False).encode('utf-8')).hexdigest()
            self.assertEqual(identity, actual_hash)
            self.assertNotIn('api.budget()["replays"] < 1', history[identity])
        observed = [event for event in events if event['stage'] == 'observed_method_invocation']
        self.assertEqual([event['improve_function_hash'] for event in observed],
                         [first.function_hash('improve'), second.function_hash('improve')])
        self.assertEqual([event['program_hash'] for event in observed], [first.hash, second.hash])

    def test_normal_task_requests_ignore_nested_provenance_but_keep_actual_source_and_hash(self):
        source = '''def improve(ctx, api):
    return api.ask("PROCESS_TASK", {"process_summary":ctx["process_summary"]})
def revise(ctx, api):
    return {"source":None}
'''
        old = ImprovementProgram(source)
        new = ImprovementProgram(source.replace('return {"source":None}', 'return {"source":None,"deferred":True}'))
        self.assertNotEqual(old.hash, new.hash)
        self.assertEqual(old.function_hash('improve'), new.function_hash('improve'))
        provider = Provider({'PROCESS_TASK': {'changes': []}, 'PROCESS_REVISE': {}})
        agent = self.agent(provider=provider)
        agent.u = old
        agent.programs = {old.hash: old.source}
        prior = ImprovementProgram(PASSIVE)
        agent.invoke(prior, 'improve', agent.context(), 'real_history_before_meta_edit')
        original = agent.context()
        original['process_summary']['self_process_events'][0]['nested_audit_labels'] = {
            'program_hash': old.hash, 'mode': 'old_slot', 'origin': 'old_meta',
            'entries': [{'program_hash': prior.hash, 'mode': 'prior_slot', 'origin': 'real_history',
                         'improve_function_hash': prior.function_hash('improve'), 'semantic_value': 7}]}

        def relabel(value):
            if isinstance(value, dict):
                return {key: ('new_' + key if key in {'program_hash', 'mode', 'origin'} else relabel(item))
                        for key, item in value.items()}
            if isinstance(value, list):
                return [relabel(item) for item in value]
            return value

        changed = copy.deepcopy(original)
        changed['process_summary']['self_process_events'] = relabel(changed['process_summary']['self_process_events'])
        for executable, context in ((old, original), (new, changed)):
            receipt, _, _ = agent.invoke(executable, 'improve', context, 'pure_meta_version_fixture')
            self.assertNotIn('error', receipt)
        self.assertEqual(len(provider.requests), 2)
        self.assertEqual(provider.requests[0], provider.requests[1])
        transmitted = json.loads(provider.requests[0]['messages'][1]['content'])['process_summary']['self_process_events']

        def assert_semantic_metadata_only(value):
            if isinstance(value, dict):
                self.assertFalse(set(value) & {'program_hash', 'mode', 'origin'})
                for item in value.values():
                    assert_semantic_metadata_only(item)
            elif isinstance(value, list):
                for item in value:
                    assert_semantic_metadata_only(item)

        assert_semantic_metadata_only(transmitted)
        self.assertEqual(transmitted[0]['source'], ast.get_source_segment(old.source, old.functions['improve']))
        self.assertEqual(transmitted[0]['improve_function_hash'], old.function_hash('improve'))
        self.assertEqual(transmitted[0]['historical_method_sources'][prior.function_hash('improve')],
                         ast.get_source_segment(prior.source, prior.functions['improve']))
        nested = transmitted[0]['nested_audit_labels']['entries'][0]
        self.assertEqual(nested['improve_function_hash'], prior.function_hash('improve'))
        self.assertEqual(nested['semantic_value'], 7)
        # The task request is normalized; the reviser still gets raw provenance
        # so that a method diagnosis can bind an execution to its real source.
        InvocationAPI(agent, old, 'fixture_revision_binding', context=original, function='revise').ask(
            'PROCESS_REVISE', {'process_summary': original['process_summary']})
        revision_events = json.loads(provider.requests[-1]['messages'][1]['content'])['process_summary']['self_process_events']
        self.assertEqual(revision_events, original['process_summary']['self_process_events'])

    def budget_fixture(self, calls):
        child = ImprovementProgram('''def improve(ctx, api):
    return api.ask("NEXT_TASK", {"task":ctx["task_input"]["public_requirements"]})
def revise(ctx, api):
    return {"source":None}
''')
        responses = {'NEXT_TASK': {'changes': [action('state_only')]},
                     'LIVE_READER': {}, 'LIVE_REPAIRER': {'changes': []}}
        for tag in ('OLD', 'NEW'):
            responses[tag + '_SCAN'] = {}
            responses[tag + '_VALIDATE'] = {}
            responses[tag + '_EMIT'] = {'source': child.source}
        provider = Provider(responses)
        agent = self.agent(calls=calls, provider=provider)
        old, new = method('OLD'), method('NEW')
        agent.seed, agent.u = old, new
        agent.programs = {old.hash: old.source, new.hash: new.source}
        return agent, old, new

    def test_four_call_branch_floor_rejects_nine_total_calls_without_dispatch(self):
        agent, old, new = self.budget_fixture(9)
        self.assertIsNone(agent.probe_meta_continuation(old, new, meta_only=True))
        self.assertEqual(agent.calls, 0)
        self.assertEqual(agent.provider.calls, 0)
        self.assertEqual(agent.meta_probes, [])

    def test_each_branch_can_spend_four_calls_and_two_live_calls_remain(self):
        agent, old, new = self.budget_fixture(10)
        probe = agent.probe_meta_continuation(old, new, meta_only=True)
        self.assertIsNotNone(probe)
        self.assertEqual(probe['equal_call_allowance'], 4)
        self.assertEqual([probe['branches'][label]['model_calls'] for label in ('old', 'new')], [4, 4])
        self.assertEqual(agent.calls, 8)
        self.assertEqual(agent.max_calls - agent.calls, 2)
        self.assertEqual(agent.logical_tokens, 800)
        self.assertFalse(probe['new_meta_measured_gain'])
        live = ImprovementProgram('''def improve(ctx, api):
    api.ask("LIVE_READER", {"remaining":api.budget()["model_calls"]})
    return api.ask("LIVE_REPAIRER", {"task":ctx["task_input"]["public_requirements"]})
def revise(ctx, api):
    return {"source":None}
''')
        receipt, cost, _ = agent.invoke(live, 'improve', agent.context(), 'fixture_live_reader_repairer')
        self.assertNotIn('error', receipt)
        self.assertEqual(cost['model_calls'], 2)
        self.assertEqual(agent.calls, agent.max_calls)
        self.assertEqual(agent.logical_tokens, 1000)
        physical_before = agent.provider.calls
        blocked, _, _ = agent.invoke(live, 'improve', agent.context(), 'fixture_after_ceiling')
        self.assertEqual(blocked['error']['type'], 'ResourceLimit')
        self.assertEqual(agent.provider.calls, physical_before)
        self.assertEqual(agent.calls, 10)


if __name__ == '__main__':
    unittest.main()

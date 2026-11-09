"""Offline integration contracts; these synthetic cases are not RSI scores."""
import copy
import json
from types import SimpleNamespace
import unittest

from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


BASE_TASK = '''def improve(ctx, api):
    return api.ask("TASK_BASE", {"requirements":ctx["task_input"]["public_requirements"]})
'''
SINGLE_TASK = '''def improve(ctx, api):
    return api.ask("TASK_SINGLE", {"requirements":ctx["task_input"]["public_requirements"]})
'''
COMPOSITION_TASK = '''def improve(ctx, api):
    proposed = api.ask("TASK_COMPOSE", {"requirements":ctx["task_input"]["public_requirements"]})
    changes = []
    for fragment in proposed["fragments"]:
        for action in fragment:
            if action not in changes:
                changes.append(action)
    return {"changes":changes}
'''
SEARCH_THEN_WEAK_RETURN_TASK = '''def improve(ctx, api):
    proposed = api.ask("TASK_SEARCH", {"requirements":ctx["task_input"]["public_requirements"]})
    api.evaluate({"changes":proposed["early"]})
    return {"changes":proposed["final"]}
'''


def action(name):
    return {'requestor': 'user', 'name': name, 'arguments': {}}


def program(task=BASE_TASK, *, tag=None):
    if tag is None:
        revise = '''def revise(ctx, api):
    return {"source":None,"deferred":True}
'''
    else:
        revise = '''def revise(ctx, api):
    return api.ask(TAG, {"source":ctx["source"],"scope":ctx["allowed_edit_scope"]})
'''.replace('TAG', repr(tag))
    return ImprovementProgram(task + '\n' + revise)


class SyntheticEnvironment:
    """A deterministic snapshot replay with two independent public switches."""
    public_instructions = {'task': 'Synthetic engineering fixture: activate both a and b.'}

    def __init__(self):
        self.executions = []
        self.stats = {'replays': 0, 'diagnostic_tool_calls': 0, 'mutating_tool_calls': 0}

    def replay_specification(self):
        return {'max_changes': 4, 'tools': [], 'read_only_tools': []}

    def execute(self, changes=()):
        changes = copy.deepcopy(list(changes))
        self.executions.append(changes)
        self.stats['replays'] += bool(changes)
        self.stats['mutating_tool_calls'] += len(changes)
        active = {value['name'] for value in changes}
        deficit = len({'a', 'b'} - active)
        return {'success': deficit == 0, 'absolute_error': deficit, 'errors': [],
                'interventions_executed': changes,
                'tool_results': [{'mutating': True} for _ in changes],
                'public_diagnostics': {'a': 'on' if 'a' in active else 'off',
                                       'b': 'on' if 'b' in active else 'off'}}


class ScriptedProvider:
    """In-memory model transport; actual InvocationAPI/model accounting runs."""
    config = SimpleNamespace(max_total_tokens=600)
    blocked_unknown = False

    def __init__(self, responses):
        self.responses = responses
        self.requests = []
        self.calls = 0
        self.used_tokens = 0

    def prepare(self, request):
        return copy.deepcopy(request), 100

    def generate(self, request):
        tag = request['messages'][0]['content'].split('\n', 1)[0]
        if tag not in self.responses:
            raise AssertionError('Unexpected synthetic model request: ' + tag)
        self.calls += 1
        self.used_tokens += 100
        self.requests.append(copy.deepcopy(request))
        response = self.responses[tag]
        return copy.deepcopy(response(request) if callable(response) else response)


class StrictMetaContinuationTests(unittest.TestCase):
    def run_probe(self, parent, adopted, responses):
        provider = ScriptedProvider(responses)
        environment = SyntheticEnvironment()
        agent = ProgramAgent(provider, phase='repair', arm='recursive', env=environment,
                             evidence_feedback=True, host_paired_revisions=True,
                             max_calls=6, max_replays=14, max_queries=4,
                             assay_after_success=False)
        agent.seed, agent.u = parent, adopted
        agent.programs = {parent.hash: parent.source, adopted.hash: adopted.source}
        probe = agent.probe_meta_continuation(parent, adopted, meta_only=True)
        self.assertIsNotNone(probe)
        self.assertEqual(probe['equal_call_allowance'], 3)
        for branch in probe['branches'].values():
            self.assertLessEqual(branch['model_calls'], probe['equal_call_allowance'])
            self.assertLessEqual(branch['replays'], 4)
        self.assertLessEqual(agent.calls, agent.max_calls)
        self.assertLessEqual(agent.replays, agent.max_replays)
        self.assertEqual(agent.logical_tokens, 100 * agent.calls)
        self.assertLessEqual(provider.calls, agent.calls)
        self.assertEqual(agent.calls, sum(value['model_calls'] for value in probe['branches'].values()))
        self.assertEqual(agent.replays, sum(value['replays'] for value in probe['branches'].values()))
        self.assertIsNone(agent.local_call_ceiling)
        self.assertIsNone(agent.local_replay_ceiling)
        self.assertIsNone(agent.local_query_ceiling)
        self.assertIsNone(agent.paired_responses)
        for request in provider.requests:
            self.assertIn('valid JSON object', request['messages'][0]['content'])
            if request['messages'][0]['content'].startswith('META_'):
                payload = json.loads(request['messages'][1]['content'])
                self.assertEqual(payload['scope'], 'task_only')
                self.assertEqual(payload['source'], adopted.source)
        return agent, probe

    def test_equal_partial_with_cheaper_deferral_is_not_admitted(self):
        parent = program(tag='META_OLD')
        adopted = program()
        old_child = program(SINGLE_TASK, tag='UNUSED_CHILD_REVISER')
        agent, probe = self.run_probe(parent, adopted, {
            'META_OLD': {'source': old_child.source},
            'TASK_SINGLE': {'changes': [action('a')]},
            'TASK_BASE': {'changes': [action('a')]}})
        old, new = probe['branches']['old'], probe['branches']['new']
        self.assertEqual(old['descendant']['outcome']['absolute_error'], 1)
        self.assertEqual(new['descendant']['outcome']['absolute_error'], 1)
        self.assertLess(new['model_calls'], old['model_calls'])
        self.assertTrue(probe['allocation_or_task_gain_before_strict_check'])
        self.assertFalse(new['descendant_generated'])
        self.assertFalse(new['descendant_task_changed'])
        self.assertFalse(probe['new_meta_policy_gain'])
        self.assertFalse(probe['new_meta_measured_gain'])
        self.assertEqual(agent.adopted, [])
        self.assertEqual(agent.u.hash, adopted.hash)

    def test_revise_only_next_candidate_is_rejected_by_task_only_scope(self):
        parent, adopted = program(tag='META_OLD'), program(tag='META_NEW')
        meta_only_child = program(tag='UNUSED_META_ONLY_REPLACEMENT')
        self.assertEqual(meta_only_child.function_hash('improve'), adopted.function_hash('improve'))
        self.assertNotEqual(meta_only_child.function_hash('revise'), adopted.function_hash('revise'))
        agent, probe = self.run_probe(parent, adopted, {
            'META_OLD': {'source': None, 'deferred': True},
            'META_NEW': {'source': meta_only_child.source},
            'TASK_BASE': {'changes': [action('a')]}})
        new = probe['branches']['new']
        self.assertEqual(new['descendant_execution_mode'], 'rejected_edit_fallback')
        self.assertEqual(new['child_hash'], adopted.hash)
        self.assertFalse(new['descendant_generated'])
        self.assertFalse(new['descendant_task_changed'])
        self.assertFalse(probe['new_meta_policy_gain'])
        self.assertFalse(probe['new_meta_measured_gain'])
        self.assertEqual(agent.adopted, [])
        self.assertEqual(agent.u.hash, adopted.hash)
        modes = [row.get('mode') for row in agent.records if row.get('stage') == 'program_execution']
        self.assertIn('continuation_new_deferred_task', modes)
        self.assertNotIn('continuation_new_descendant', modes)

    def test_changed_composition_method_and_actual_success_can_be_admitted(self):
        parent, adopted = program(tag='META_OLD'), program(tag='META_NEW')
        old_child = program(SINGLE_TASK, tag='UNUSED_OLD_CHILD_META')
        new_child = program(COMPOSITION_TASK, tag='UNUSED_NEW_CHILD_META')
        agent, probe = self.run_probe(parent, adopted, {
            'META_OLD': {'source': old_child.source},
            'META_NEW': {'source': new_child.source},
            'TASK_SINGLE': {'changes': [action('a')]},
            'TASK_COMPOSE': {'fragments': [[action('a')], [action('b')]]}})
        old, new = probe['branches']['old'], probe['branches']['new']
        self.assertFalse(old['branch_best']['outcome']['success'])
        self.assertFalse(new['revision_best']['outcome']['success'])
        self.assertTrue(new['task_best']['outcome']['success'])
        self.assertTrue(new['descendant_generated'])
        self.assertTrue(new['descendant_task_changed'])
        self.assertNotEqual(old['behavior_hash'], new['behavior_hash'])
        self.assertTrue(probe['new_meta_policy_gain'])
        self.assertTrue(probe['new_meta_measured_gain'])
        self.assertIn(new['child_hash'], agent.adopted)
        self.assertEqual(agent.u.hash, new['child_hash'])
        self.assertEqual(agent.u.function_hash('revise'), adopted.function_hash('revise'))
        self.assertTrue(agent.incumbent['outcome']['success'])
        executions = [row for row in agent.records if row.get('stage') == 'program_execution'
                      and row.get('function') == 'improve']
        self.assertEqual(len(executions), 2)

    def test_old_internal_success_with_failed_final_return_blocks_false_gain(self):
        parent, adopted = program(tag='META_OLD'), program(tag='META_NEW')
        old_child = program(SEARCH_THEN_WEAK_RETURN_TASK, tag='UNUSED_OLD_CHILD_META')
        new_child = program(COMPOSITION_TASK, tag='UNUSED_NEW_CHILD_META')
        agent, probe = self.run_probe(parent, adopted, {
            'META_OLD': {'source': old_child.source},
            'META_NEW': {'source': new_child.source},
            'TASK_SEARCH': {'early': [action('a'), action('b')], 'final': [action('a')]},
            'TASK_COMPOSE': {'fragments': [[action('a')], [action('b')]]}})
        old, new = probe['branches']['old'], probe['branches']['new']
        self.assertFalse(old['descendant']['outcome']['success'])
        self.assertTrue(old['task_best']['outcome']['success'])
        self.assertTrue(old['branch_best']['outcome']['success'])
        self.assertTrue(any(row['outcome']['success'] for row in old['all_observations']))
        self.assertTrue(new['descendant']['outcome']['success'])
        self.assertTrue(new['descendant_task_changed'])
        self.assertTrue(probe['allocation_or_task_gain_before_strict_check'])
        self.assertFalse(probe['new_meta_policy_gain'])
        self.assertFalse(probe['new_meta_measured_gain'])
        self.assertEqual(agent.adopted, [])
        self.assertEqual(agent.u.hash, adopted.hash)
        self.assertTrue(agent.incumbent['outcome']['success'])

    def run_sham(self, candidate, *, generate_transient_task=False):
        parent = program(tag='META_SHAM_OLD')
        strong_descendant = program(COMPOSITION_TASK, tag='UNUSED_SHAM_CHILD_META')

        def old_revision(request):
            payload = json.loads(request['messages'][1]['content'])
            if payload['scope'] == 'task_or_meta':
                return {'source': candidate.source, 'change_summary': 'Synthetic paid candidate for sham discard.'}
            if generate_transient_task:
                return {'source': strong_descendant.source}
            return {'source': None, 'deferred': True}

        provider = ScriptedProvider({
            'META_SHAM_OLD': old_revision,
            # An erroneously executed discarded meta candidate would generate
            # a stronger task child, so this fixture detects more than labels.
            'META_SHAM_NEW': {'source': strong_descendant.source},
            'TASK_BASE': {'changes': [action('a')]},
            'TASK_COMPOSE': {'fragments': [[action('a')], [action('b')]]}})
        provider.config = SimpleNamespace(max_total_tokens=800)
        agent = ProgramAgent(provider, phase='repair', arm='recursive', env=SyntheticEnvironment(),
                             evidence_feedback=True, allocation_control=True, host_paired_revisions=True,
                             revision_on_entry=True, max_calls=8, max_replays=20, max_queries=4,
                             max_rounds=1, max_neutral_parents=0, assay_after_success=False)
        agent.seed = agent.u = parent
        agent.programs = {parent.hash: parent.source}
        agent.trials = [copy.deepcopy(agent.incumbent)]
        result = agent.run()
        self.assertEqual(len(agent.updates), 1)
        update = agent.updates[0]
        self.assertEqual(update['edit_cost']['model_calls'], 1)
        self.assertEqual(update['edit_cost']['tokens'], 100)
        self.assertEqual(update['allocation_control_discarded_edit'], candidate.hash)
        self.assertEqual(agent.programs[candidate.hash], candidate.source)
        self.assertFalse(update['admitted'])
        self.assertEqual(agent.adopted, [])
        self.assertEqual(agent.activated, [])
        self.assertEqual(agent.u.hash, parent.hash)
        self.assertLessEqual(agent.calls, agent.max_calls)
        self.assertLessEqual(agent.replays, agent.max_replays)
        self.assertEqual(agent.logical_tokens, agent.calls * 100)
        self.assertEqual(result['best']['outcome']['success'], generate_transient_task)
        candidate_runs = [row for row in agent.records if row.get('stage') == 'program_execution'
                          and row.get('program_hash') == candidate.hash]
        self.assertEqual(candidate_runs, [])
        self.assertFalse(any(request['messages'][0]['content'].startswith('META_SHAM_NEW')
                             for request in provider.requests))
        return agent, parent, update

    def test_allocation_sham_pays_meta_candidate_but_continues_with_old_reviser_twice(self):
        candidate = program(tag='META_SHAM_NEW')
        agent, parent, update = self.run_sham(candidate, generate_transient_task=True)
        self.assertEqual(update['edit_scope'], 'meta_only')
        self.assertEqual(len(agent.meta_probes), 1)
        probe = agent.meta_probes[0]
        self.assertEqual(probe['allocation_control_discarded_meta'], candidate.hash)
        for label in ('old', 'new'):
            branch = probe['branches'][label]
            self.assertEqual(branch['meta_hash'], parent.hash)
            self.assertTrue(branch['descendant']['outcome']['success'])
            transient = ImprovementProgram(agent.programs[branch['child_hash']])
            self.assertEqual(transient.function_hash('revise'), parent.function_hash('revise'))
        self.assertFalse(probe['new_meta_policy_gain'])
        self.assertFalse(probe['new_meta_measured_gain'])
        meta_runs = [row for row in agent.records if row.get('stage') == 'program_execution'
                     and row.get('function') == 'revise' and row.get('mode', '').startswith('continuation_')]
        self.assertEqual(len(meta_runs), 2)
        for row in meta_runs:
            self.assertEqual(row['program_hash'], parent.hash)
            # The sham keeps the proposed source as the matched prompt input;
            # only the executable reviser stays fixed to the old program.
            self.assertEqual(row['context']['source'], candidate.source)

    def test_allocation_sham_also_discards_paid_task_only_candidate(self):
        candidate = program(COMPOSITION_TASK, tag='META_SHAM_OLD')
        agent, parent, update = self.run_sham(candidate)
        self.assertEqual(update['edit_scope'], 'task_only')
        self.assertEqual(agent.meta_probes, [])
        probes = [row for row in agent.records if row.get('stage') == 'program_execution'
                  and row.get('function') == 'improve' and row.get('mode') in {'old_U_probe', 'new_U_probe'}]
        self.assertEqual(len(probes), 2)
        self.assertEqual({row['program_hash'] for row in probes}, {parent.hash})


if __name__ == '__main__':
    unittest.main()

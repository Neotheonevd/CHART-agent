"""Offline record/context checks; these fixtures make no model requests."""
import copy
import unittest

from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


class NoModel:
    def generate(self, request):
        raise AssertionError('Revision-evidence fixtures must not call a model')


class RepairEnvironment:
    public_instructions = {'goal':'Restore the documented connection'}

    def execute(self):
        return {'public_diagnostics':{}, 'errors':[], 'interventions_executed':[],
                'tool_results':[], 'absolute_error':2, 'success':False}

    def replay_specification(self):
        return {'max_changes':3, 'read_only_tools':[], 'tools':[
            {'requestor':'user', 'name':'enable_wifi',
             'parameters':{'type':'object', 'properties':{}}}]}


FRONTIER = ImprovementProgram('''def improve(ctx, api):
    return {"changes":[]}

def revise(ctx, api):
    return {"hypotheses":api.frontier(ctx["frontier_limit"])}
''')


def agent(*, replays=8, partial=False):
    env = RepairEnvironment()
    initial = None
    if partial:
        changes = [{'requestor':'user', 'name':'toggle_wifi', 'arguments':{}}]
        initial = {'changes':changes, 'outcome':dict(env.execute(),
            interventions_executed=copy.deepcopy(changes), tool_results=[{'mutating':True}])}
    return ProgramAgent(NoModel(), phase='repair', env=env, initial=initial,
                        host_paired_revisions=True, frontier_repair=True,
                        max_replays=replays)


def invoke_frontier(instance, limit):
    context = instance.context()
    context['frontier_limit'] = limit
    result, _, _ = instance.invoke(FRONTIER, 'revise', context, 'offline_frontier')
    if result.get('error'):
        raise AssertionError(result['error'])
    return result


class RevisionEvidenceTests(unittest.TestCase):
    def test_empty_frontier_is_an_attempt_visible_in_the_next_context(self):
        instance = agent()
        self.assertEqual(invoke_frontier(instance, 3), {'hypotheses':[]})
        record = next(r for r in instance.records if r['stage'] == 'public_action_frontier')
        self.assertEqual((record['limit'], record['effective_limit']), (3, 3))
        evidence = instance.context()['process_summary']['revision_evidence']
        self.assertEqual(evidence['frontier_invocations'], 0)
        self.assertEqual(evidence['frontier_attempts'], 1)
        self.assertEqual(evidence['empty_frontier_attempts'], 1)
        self.assertEqual(evidence['recent_frontier_attempts'],
            [{'limit':3, 'effective_limit':3, 'hypotheses_count':0}])

    def test_nonempty_frontier_preserves_the_historical_counter(self):
        instance = agent(replays=1, partial=True)
        self.assertEqual(len(invoke_frontier(instance, 3)['hypotheses']), 1)
        evidence = instance.context()['process_summary']['revision_evidence']
        self.assertEqual(evidence['frontier_invocations'], 1)
        self.assertEqual(evidence['frontier_attempts'], 1)
        self.assertEqual(evidence['empty_frontier_attempts'], 0)
        self.assertEqual(evidence['recent_frontier_attempts'],
            [{'limit':3, 'effective_limit':1, 'hypotheses_count':1}])

    def test_recent_attempts_are_bounded_without_truncating_total_counts(self):
        instance = agent()
        for limit in (1, 2, 3, 4, 5):
            invoke_frontier(instance, limit)
        evidence = instance.context()['process_summary']['revision_evidence']
        self.assertEqual(evidence['frontier_attempts'], 5)
        self.assertEqual(evidence['empty_frontier_attempts'], 5)
        self.assertEqual([r['limit'] for r in evidence['recent_frontier_attempts']], [2, 3, 4, 5])

    def test_legacy_record_limits_stay_unknown_and_exhausted_call_is_recorded(self):
        instance = agent(replays=0)
        instance.records.append({'stage':'public_action_frontier', 'hypotheses':[]})
        invoke_frontier(instance, 2)
        evidence = instance.context()['process_summary']['revision_evidence']
        self.assertEqual(evidence['frontier_attempts'], 2)
        self.assertEqual(evidence['frontier_invocations'], 0)
        self.assertEqual(evidence['recent_frontier_attempts'], [
            {'limit':None, 'effective_limit':None, 'hypotheses_count':0},
            {'limit':2, 'effective_limit':0, 'hypotheses_count':0}])


if __name__ == '__main__':
    unittest.main()

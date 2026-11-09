"""Pre-draft immutable action acquisition contracts; no network or gold."""
import copy
import hashlib
import unittest

from v28_rsi.core import V28Checkpoint, original
from v28_rsi.discriminating_feedback import source_contrast_receipt, source_signal
from v28_rsi.program_agent import InvocationAPI, ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram, ProgramError


SOURCE = '''def improve(ctx, api):
    return {"patch":None}
def revise(ctx, api):
    return {"source":None}
'''


class Provider:
    def __init__(self, response=None):
        self.response = response if response is not None else {'verdict': 'inconclusive', 'reason': 'Synthetic trace is inconclusive.'}
        self.calls = 0
        self.used_tokens = 0
        self.requests = []

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 10
        self.requests.append(copy.deepcopy(request))
        return copy.deepcopy(self.response)


class RepairEnvironment:
    public_instructions = {'task': 'Synthetic repair fixture.'}

    def execute(self, changes=()):
        return {'success': False, 'absolute_error': 1, 'errors': [], 'public_diagnostics': {}}

    def replay_specification(self):
        return {'read_only_tools': []}


class ActionSourceAcquisitionTests(unittest.TestCase):
    def fixture(self, *, enabled=True, response=None):
        history = [{'name': 'Agent' + str(i), 'content': 'prefix action marker ' + str(i) + '; observed result ' + str(i)}
                   for i in range(5)]
        cards = []
        for step, event in enumerate(history):
            agent = event['name']
            offset = 7 if step == 3 else 0
            cards.append({'id': 'H' + hashlib.sha256((agent.casefold() + '\0' + str(step)).encode()).hexdigest()[:10],
                          'agent': agent, 'recorded_speaker': agent, 'speaker_conflict': False, 'step': step,
                          'source_total_chars': len(event['content']),
                          'source_windows': [{'offset': offset, 'content': event['content'][offset:], 'partial': offset != 0}],
                          'explanations': []})
        payload = {'task': 'Synthetic diagnostic fixture.', 'reference_task_answer': None,
                   'event_cards': cards,
                   'evidence': [{'id': 'E' + str(i), 'step': i, 'offset': 0, 'content': event['content']}
                                for i, event in enumerate(history)], 'source_observations': []}
        state = V28Checkpoint('action-acquisition-fixture', original.make_request('action-acquisition-fixture', payload))
        state.register_history(history)
        decision = {'agent': history[0]['name'], 'step': 0, 'selected_candidate_id': cards[0]['id'],
                    'selected_event': {'source_step': 0, 'quote': 'action marker 0'},
                    'reason': 'Fallible existing responsibility explanation; fixture only.'}
        provider = Provider(response)
        agent = ProgramAgent(provider, phase='diagnosis', checkpoint=state, decision=decision,
                             history=history, evidence_feedback=True, host_paired_revisions=True,
                             action_source_acquisition=enabled, max_calls=12)
        program = ImprovementProgram(SOURCE)
        agent.seed = agent.u = program
        agent.programs = {program.hash: program.source}
        self.assertEqual(agent.source_verification_steps, [3, 4])
        return agent, cards, history

    def api(self, agent, *, context=None, function='improve', stage='fixture_acquisition'):
        return InvocationAPI(agent, agent.u, stage, context=context or agent.context(), function=function)

    def patch(self, cards, step):
        return {'card_id': cards[step]['id'], 'action': 'Investigate the recorded action.',
                'failure_influence': 'Its alleged dependency remains a hypothesis.',
                'responsibility_boundary': 'Distinguish the action from inherited observations.',
                'premises': [{'conclusion': 'This original action occurred.', 'warrant': 'Exact unchanged source.',
                              'status': 'supported', 'citations': [{'evidence_id': 'E' + str(step)}]}]}

    def contrast_spec(self, cards, challenger, verification_step):
        return {'cards': [cards[0]['id'], cards[challenger]['id']], 'observable': 'The recorded tool result status.',
                'predictions': ['The status is ready.', 'The status is not ready.'], 'steps': [verification_step]}

    def test_acquisition_returns_exact_source_without_mutating_facts_or_registry(self):
        agent, cards, history = self.fixture()
        state = agent.checkpoint
        before = (state.legacy_request(), state.evolution_view(), copy.deepcopy(state._registry))
        context = agent.context()
        frozen = copy.deepcopy(context)
        api = self.api(agent, context=context)
        self.assertIn('acquire_action', api.public_methods)
        with self.assertRaises(ProgramError):
            api.read([3])
        result = api.acquire_action(cards[3]['id'])
        self.assertEqual(set(result), {'card_id', 'step', 'source_windows', 'discovery', 'remaining_reserved_steps'})
        self.assertEqual(result['card_id'], cards[3]['id'])
        self.assertEqual(result['step'], 3)
        self.assertEqual(result['source_windows'], cards[3]['source_windows'])
        self.assertEqual(result['source_windows'][0]['offset'], 7)
        for window in result['source_windows']:
            self.assertEqual(window['content'], history[3]['content'][window['offset']:window['offset'] + len(window['content'])])
        self.assertEqual(result['remaining_reserved_steps'], [4])
        self.assertEqual(api.context['source_discovery'], result['discovery'])
        self.assertEqual(api.context['task_input'], result['discovery'])
        self.assertEqual(context, frozen)
        self.assertEqual(agent.provider.calls, 0)
        self.assertEqual(before, (state.legacy_request(), state.evolution_view(), state._registry))
        state.verify_invariants()
        record = [row for row in agent.records if row.get('stage') == 'source_action_acquisition'][-1]
        self.assertEqual(record['card_id'], cards[3]['id'])
        self.assertEqual(record['step'], 3)
        self.assertEqual(record['source_windows'], cards[3]['source_windows'])
        self.assertEqual(record['remaining_reserved_steps'], [4])
        self.assertTrue(record['source_exposed'])
        self.assertEqual(agent.differential_contrasts(0, len(agent.records)), 0)
        result['source_windows'][0]['content'] = 'Mutation of a returned copy'
        self.assertEqual(before, (state.legacy_request(), state.evolution_view(), state._registry))

    def test_acquired_step_cannot_verify_but_other_reserved_step_remains_available(self):
        agent, cards, _ = self.fixture()
        api = self.api(agent)
        acquired = api.acquire_action(cards[3]['id'])
        self.assertEqual(acquired['discovery']['reserved_steps'], [4])
        with self.assertRaises(ProgramError):
            api.read([4])
        rejected = api.test_source(self.contrast_spec(cards, 3, 3), self.patch(cards, 3))
        self.assertEqual(rejected['status'], 'invalid_test')
        self.assertEqual(agent.provider.calls, 0)
        # A fresh invocation retains the same locally acquired packet; step 4
        # is still a legal verification source, while step 3 remains known.
        remaining_api = self.api(agent, context=api.context, stage='fixture_remaining_verification')
        receipt = remaining_api.test_source(self.contrast_spec(cards, 3, 4), self.patch(cards, 3))
        self.assertNotEqual(receipt['status'], 'invalid_test')
        self.assertEqual(agent.provider.calls, 1)

    def test_acquired_exact_quote_is_already_observed_and_has_no_novelty_credit(self):
        agent, cards, _ = self.fixture()
        api = self.api(agent)
        acquired = api.acquire_action(cards[3]['id'])
        raw = {'verdict': 'B', 'direct_conflict': True, 'predictions_follow_hypotheses': True,
               'same_observable': True, 'relevant_to_responsibility': True,
               'citations': [{'evidence_id': 'E3'}]}
        receipt = source_contrast_receipt(agent.checkpoint, self.contrast_spec(cards, 3, 3), raw, acquired['discovery'])
        self.assertEqual(receipt['status'], 'already_observed')
        self.assertIsNone(source_signal(receipt))
        self.assertEqual(agent.differential_contrasts(0, len(agent.records)), 0)

    def test_real_improve_interpreter_can_acquire_before_returning_an_abstention(self):
        agent, cards, _ = self.fixture()
        executable = ImprovementProgram('''def improve(ctx, api):
    acquired = api.acquire_action(ctx["requested_action"])
    return {"patch":None}
def revise(ctx, api):
    return {"source":None}
''')
        context = agent.context()
        context['requested_action'] = cards[3]['id']
        frozen = copy.deepcopy(context)
        receipt, cost, _ = agent.invoke(executable, 'improve', context, 'fixture_real_interpreter')
        self.assertNotIn('error', receipt)
        self.assertFalse(receipt['outcome']['point_changed'])
        self.assertEqual(cost['model_calls'], 0)
        self.assertEqual(agent.provider.calls, 0)
        self.assertEqual(context, frozen)
        record = [row for row in agent.records if row.get('stage') == 'source_action_acquisition'][-1]
        self.assertEqual(record['mode'], 'fixture_real_interpreter')
        self.assertEqual(record['program_hash'], executable.hash)
        self.assertEqual(record['remaining_reserved_steps'], [4])

    def test_phase_profile_current_unknown_and_once_guards(self):
        agent, cards, _ = self.fixture()
        with self.assertRaises(ProgramError):
            self.api(agent, function='revise').acquire_action(cards[3]['id'])
        disabled, disabled_cards, _ = self.fixture(enabled=False)
        with self.assertRaises(ProgramError):
            self.api(disabled).acquire_action(disabled_cards[3]['id'])
        repair = ProgramAgent(Provider(), phase='repair', env=RepairEnvironment(), evidence_feedback=True,
                              action_source_acquisition=True)
        with self.assertRaises(ProgramError):
            self.api(repair).acquire_action(cards[3]['id'])
        for chosen in (cards[0]['id'], 'UNKNOWN_ORIGINAL_CARD', None):
            with self.subTest(card=chosen), self.assertRaises(ProgramError):
                self.api(agent).acquire_action(chosen)
        api = self.api(agent)
        api.acquire_action(cards[3]['id'])
        with self.assertRaises(ProgramError):
            api.acquire_action(cards[4]['id'])
        self.assertEqual(api.context['source_discovery']['reserved_steps'], [4])

    def test_acquisition_must_precede_drafting_testing_or_evaluation(self):
        for response in ({'patch': None}, {'patches': []}):
            with self.subTest(response=response):
                agent, cards, _ = self.fixture(response=response)
                api = self.api(agent)
                api.ask('Synthetic draft response', {})
                with self.assertRaises(ProgramError):
                    api.acquire_action(cards[3]['id'])
        for boundary in ('test_source', 'evaluate'):
            with self.subTest(boundary=boundary):
                agent, cards, _ = self.fixture()
                api = self.api(agent)
                if boundary == 'test_source':
                    api.test_source({'malformed_test': True}, {})
                else:
                    api.evaluate({'patch': None})
                with self.assertRaises(ProgramError):
                    api.acquire_action(cards[3]['id'])
        # Selecting an event without producing a draft patch is still allowed.
        agent, cards, _ = self.fixture(response={'card_id': 'selector output only'})
        api = self.api(agent)
        api.ask('Synthetic action selector', {})
        self.assertEqual(api.acquire_action(cards[3]['id'])['step'], 3)

    def test_paired_frozen_contexts_do_not_leak_local_acquisition_and_union_after_pair(self):
        agent, cards, _ = self.fixture()
        frozen = agent.context()
        before = copy.deepcopy(frozen)
        agent.begin_response_pair()
        old = self.api(agent, context=frozen, stage='old_fixture_branch')
        self.assertEqual(old.context['source_discovery']['reserved_steps'], [3, 4])
        old.acquire_action(cards[3]['id'])
        agent.next_response_branch()
        new = self.api(agent, context=frozen, stage='new_fixture_branch')
        self.assertEqual(new.context['source_discovery']['reserved_steps'], [3, 4])
        self.assertNotIn(3, [event['step'] for event in new.context['source_discovery']['discovery_windows']])
        new.acquire_action(cards[4]['id'])
        self.assertEqual(old.context['source_discovery']['reserved_steps'], [4])
        self.assertEqual(new.context['source_discovery']['reserved_steps'], [3])
        self.assertNotIn(4, [event['step'] for event in old.context['source_discovery']['discovery_windows']])
        self.assertNotIn(3, [event['step'] for event in new.context['source_discovery']['discovery_windows']])
        self.assertEqual(frozen, before)
        agent.end_response_pair()
        after = agent.context()['source_discovery']
        self.assertEqual(after['reserved_steps'], [])
        self.assertEqual(agent.source_verification_steps, [3, 4])
        self.assertEqual({event['step'] for event in after['discovery_windows']}, set(range(5)))
        self.assertEqual(agent.provider.calls, 0)
        self.assertEqual(agent.differential_contrasts(0, len(agent.records)), 0)


if __name__ == '__main__':
    unittest.main()

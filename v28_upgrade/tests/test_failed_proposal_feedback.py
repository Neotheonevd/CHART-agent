"""Engineering-only validation feedback, with no model/API requests."""
import copy
import json
import unittest
from unittest.mock import patch as mock_patch

from v28_rsi.core import V28Checkpoint, original
from v28_rsi.program_agent import ProgramAgent, InvocationAPI
from v28_rsi.program_runtime import ImprovementProgram


class NoModel:
    calls = 0
    used_tokens = 0

    def generate(self, request):
        raise AssertionError('No model call belongs in these offline fixtures')


def fixture():
    histories = [{'name':'Agent', 'content':text} for text in
                 ('visible old action', 'visible alternative action', 'RESERVED_SOURCE_SECRET')]
    cards = [{'id':'card'+str(i), 'agent':'Agent', 'recorded_speaker':'Agent',
              'speaker_conflict':False, 'step':i, 'source_total_chars':len(row['content']),
              'source_windows':[{'offset':0, 'content':row['content']}], 'explanations':[]}
             for i,row in enumerate(histories)]
    state = V28Checkpoint('invalid-proposal-fixture', original.make_request('invalid-proposal-fixture',
        {'task':'Check the observed action', 'event_cards':cards, 'evidence':[],
         'source_observations':[], 'reference_task_answer':None}))
    state.register_history(histories)
    instance = ProgramAgent(NoModel(), phase='diagnosis', checkpoint=state,
        decision={'agent':'Agent', 'step':0, 'selected_candidate_id':'card0', 'reason':'Visible old action'},
        history=histories, host_paired_revisions=True, evidence_feedback=True)
    proposal = {'patch':{'card_id':'card1', 'action':'Inspect a visible alternative',
        'failure_influence':'A hypothesis to verify', 'responsibility_boundary':'Observed action only',
        'premises':[{'conclusion':'The alternative action is visible', 'warrant':'Exact original text',
                     'status':'established', 'citations':[{'card_id':'card1', 'quote':'visible alternative action'}]}]},
        'test':{'cards':['card0','card1'], 'observable':'The observed action',
                'predictions':['old action','alternative action'], 'steps':[2]}}
    return instance, proposal


class FailedProposalFeedbackTests(unittest.TestCase):
    def test_invalid_status_and_card_pair_reach_reviser_without_model_calls(self):
        instance, proposal = fixture()
        api = InvocationAPI(instance, instance.u, 'offline_task', context=instance.context())
        before = instance.checkpoint.hash
        with self.assertRaisesRegex(ValueError, 'Decisive premise schema mismatch'):
            api.evaluate(proposal)
        self.assertEqual(instance.checkpoint.hash, before)
        record = next(r for r in instance.records if r['stage']=='proposal_validation_failure')
        self.assertEqual(record['failure_boundary'], 'append_explanation')
        self.assertEqual(record['error_type'], 'ValueError')
        self.assertEqual(record['proposal'], proposal)
        self.assertEqual(record['failed_patch']['premises'][0]['status'], 'established')
        reviser = ImprovementProgram('''def improve(ctx, api):
    return {"patch":None}

def revise(ctx, api):
    return {"feedback":ctx["process_summary"]["revision_evidence"]["recent_invalid_proposals"]}
''')
        observed, _, _ = instance.invoke(reviser, 'revise', instance.context(), 'offline_reviser')
        self.assertEqual(observed['feedback'][0]['proposal']['test']['cards'], ['card0','card1'])
        self.assertNotIn('RESERVED_SOURCE_SECRET', json.dumps(observed))
        self.assertEqual(instance.calls, 0)

    def test_dropped_test_pair_is_recovered_only_from_matching_recorded_response(self):
        instance, proposal = fixture()
        api = InvocationAPI(instance, instance.u, 'offline_task', context=instance.context())
        # A previously recorded output is fixture data; no provider is invoked.
        instance.records.append({'stage':'offline_task:ask', 'program_hash':instance.u.hash,
                                 'response':copy.deepcopy(proposal)})
        with self.assertRaises(ValueError):
            api.evaluate({'patch':proposal['patch']})
        record = instance.records[-1]
        self.assertEqual(record['proposal_origin'], 'recorded_model_response')
        self.assertEqual(record['model_record_index'], 0)
        self.assertEqual(record['proposal']['test']['cards'], ['card0','card1'])
        self.assertNotIn('test', record['evaluated_proposal'])
        self.assertEqual(instance.calls, 0)

    def test_later_comparator_error_is_not_mislabelled_as_patch_validation(self):
        instance, proposal = fixture()
        proposal['patch']['premises'][0]['status'] = 'unknown'
        api = InvocationAPI(instance, instance.u, 'offline_task', context=instance.context())
        with mock_patch.object(instance, 'model', side_effect=ValueError('Comparator fixture error')):
            with self.assertRaisesRegex(ValueError, 'Comparator fixture error'):
                api.evaluate(proposal)
        self.assertFalse(any(r['stage']=='proposal_validation_failure' for r in instance.records))
        self.assertEqual(instance.calls, 0)

    def test_recent_feedback_is_bounded_and_preserves_malformed_structure(self):
        instance, proposal = fixture()
        for i in range(6):
            submitted = copy.deepcopy(proposal)
            submitted['patch']['premises'][0]['status'] = 'bad_status_'+str(i)
            submitted['patch']['action'] = 'x'*3000
            api = InvocationAPI(instance, instance.u, 'offline_task', context=instance.context())
            with self.assertRaises(ValueError):
                api.evaluate(submitted)
        recent = instance.context()['process_summary']['revision_evidence']['recent_invalid_proposals']
        self.assertEqual(len(recent), 4)
        self.assertEqual([r['failed_patch']['premises'][0]['status'] for r in recent],
                         ['bad_status_2','bad_status_3','bad_status_4','bad_status_5'])
        self.assertTrue(all(r['proposal_truncated'] and len(r['proposal']['patch']['action'])==2000 for r in recent))
        malformed = copy.deepcopy(proposal)
        malformed['patch']['premises'] = [None]
        with self.assertRaises(TypeError):
            InvocationAPI(instance, instance.u, 'offline_task', context=instance.context()).evaluate(malformed)
        self.assertEqual(instance.records[-1]['failed_patch']['premises'], [None])
        self.assertEqual(instance.records[-1]['error_type'], 'TypeError')
        self.assertEqual(instance.calls, 0)


if __name__ == '__main__':
    unittest.main()

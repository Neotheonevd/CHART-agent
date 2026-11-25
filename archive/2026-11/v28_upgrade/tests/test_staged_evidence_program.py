"""Offline staged-source control flow; no provider or benchmark labels."""
import copy
import unittest

from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.staged_evidence_program_seed import staged_evidence_program


def packet():
    return {'current_decision':{'selected_candidate_id':'old','reason':'The old event authored a commitment',
                                'selected_event':{'source_step':0,'quote':'old action'}},
            'event_catalog':[{'id':'old','step':0},{'id':'new','step':1},{'id':'check','step':2}],
            'discovery_windows':[{'id':'old','windows':[{'content':'old action'}]}],
            'evidence':[], 'reserved_steps':[1,2]}


def proposal():
    return {'patch':{'card_id':'new','action':'A source-grounded alternative',
        'failure_influence':'A hypothesis to compare', 'responsibility_boundary':'The authored action only',
        'premises':[{'conclusion':'The new action exists','warrant':'Acquired immutable source',
                     'status':'supported','citations':[{'card_id':'new','quote':'new action'}]}]},
        'test':{'cards':['old','new'],'observable':'A responsibility-relevant observed property',
                'predictions':['old prediction','new prediction'],'steps':[2]}}


class StagedAPI:
    public_methods = {'ask','acquire_action','budget','test_source'}

    def __init__(self, *, selected='new', remaining=None, acquisition_error=False):
        self.selected = selected
        self.remaining = [2] if remaining is None else remaining
        self.acquisition_error = acquisition_error
        self.events = []
        self.asks = []
        self.draft = proposal()
        self.verified_patch = None

    def ask(self, instruction, payload):
        self.asks.append((instruction,copy.deepcopy(payload)))
        if instruction.startswith('Select ONE original event'):
            self.events.append('selector')
            return {'card_id':self.selected,'reason':'Engineering selector fixture'}
        if instruction.startswith('Draft ONE complete'):
            self.events.append('draft')
            return copy.deepcopy(self.draft)
        if instruction=='VERIFY_FIXTURE':
            self.events.append('verification_model')
            return {}
        raise AssertionError('Unexpected ask')

    def acquire_action(self, card_id):
        self.events.append('acquire')
        if self.acquisition_error:
            return {'error':'Synthetic acquisition refusal'}
        visible = packet()
        visible['discovery_windows'].append({'id':card_id,'windows':[{'content':'new action'}]})
        visible['reserved_steps'] = list(self.remaining)
        return {'card_id':card_id,'step':1,'source_windows':[{'offset':0,'content':'new action'}],'discovery':visible,
                'remaining_reserved_steps':list(self.remaining)}

    def budget(self):
        return {'model_calls':8-len(self.asks)}

    def test_source(self, test, patch):
        self.events.append('test_source')
        self.verified_patch = copy.deepcopy(patch)
        self.ask('VERIFY_FIXTURE',{'test':test,'patch':patch})
        return {'status':'source_supported_contrast','supported_card':'new',
                'reason':'Fixture verified independent source','citations':[{'card_id':'check','quote':'later result'}]}


def run(api, *, terminals=False):
    context = {'phase':'diagnosis','task_input':packet(),
               'process_summary':{'revision_evidence':{'missing_terminal_cards':['old'] if terminals else []}}}
    return staged_evidence_program().run('improve',context,api,steps=60000)


class StagedEvidenceProgramTests(unittest.TestCase):
    def test_acquisition_precedes_drafting_and_verification_never_backfills_patch(self):
        api = StagedAPI()
        result = run(api,terminals=True)
        self.assertEqual(api.events,['selector','acquire','draft','test_source','verification_model'])
        self.assertEqual(len(api.asks),3)
        self.assertEqual(api.asks[1][1]['selected_card_id'],'new')
        self.assertEqual(api.asks[1][1]['task_input']['discovery_windows'][-1]['windows'][0]['content'],'new action')
        self.assertEqual(result['patch'],proposal()['patch'])
        self.assertEqual(result['patch'],api.verified_patch)
        self.assertNotIn('later result',str(result))
        self.assertEqual(result['judger_lens'],'terminal_sources')

    def test_decline_unknown_current_and_failed_acquisition_preserve_no_patch(self):
        for selected,refused in ((None,False),('invented-id',False),('old',False),('new',True)):
            with self.subTest(selected=selected,refused=refused):
                api = StagedAPI(selected=selected,acquisition_error=refused)
                self.assertIsNone(run(api)['patch'])
                self.assertEqual(len(api.asks),1)
                self.assertNotIn('draft',api.events)
                self.assertNotIn('test_source',api.events)

    def test_no_remaining_independent_source_or_acquired_step_never_verifies(self):
        for remaining,steps in (([],[2]),([1],[1]),([2],[1]),([2],[1,2])):
            with self.subTest(remaining=remaining,steps=steps):
                api = StagedAPI(remaining=remaining)
                api.draft['test']['steps'] = steps
                result = run(api)
                self.assertIsNotNone(result['patch'])
                self.assertEqual(api.events,['selector','acquire','draft'])
                self.assertEqual(len(api.asks),2)
                self.assertNotIn(1,api.asks[1][1]['remaining_reserved_steps'])

    def test_draft_for_an_unselected_event_is_not_forwarded(self):
        api = StagedAPI()
        api.draft['patch']['card_id'] = 'old'
        self.assertIsNone(run(api)['patch'])
        self.assertNotIn('test_source',api.events)

    def test_only_the_diagnosis_function_body_changes(self):
        old,new = evidence_program(),staged_evidence_program()
        self.assertEqual(old.function_hash('revise'),new.function_hash('revise'))
        self.assertEqual(old.source.split('    feedback = ctx.get("process_summary",{}).get("discriminating_feedback",{})',1)[1],
                         new.source.split('    feedback = ctx.get("process_summary",{}).get("discriminating_feedback",{})',1)[1])
        self.assertIn('predictions[0] must follow from current_decision.reason and selected_event',new.source)


if __name__=='__main__':
    unittest.main()

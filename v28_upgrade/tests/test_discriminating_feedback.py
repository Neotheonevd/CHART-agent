import unittest

import json
from v28_rsi.discriminating_feedback import (action_contrast, discovery_packet,
                                            source_contrast_receipt, source_signal)
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.core import V28Checkpoint, original
from v28_rsi.evidence_program_seed import evidence_program


def replay(actions, error, *, tool_errors=(), mutating=True):
    return {'proposal':{'changes':actions},'outcome':{'interventions_executed':actions,
            'errors':list(tool_errors),'absolute_error':error,
            'tool_results':[{'mutating':mutating} for _ in actions]}}


class DiscriminationTests(unittest.TestCase):
    def test_single_action_credit_requires_complete_ordered_clean_pair(self):
        actual=action_contrast(replay(['a','c'],2), replay(['a','b','c'],1), 1)
        self.assertEqual(actual['goal_deficit_reduction'],1)
        self.assertIsNone(action_contrast(replay(['c','a'],2), replay(['a','b','c'],1), 1))
        self.assertIsNone(action_contrast(replay(['a','c'],2), replay(['a','b','c'],1,tool_errors=['bad']), 1))
        self.assertIsNone(action_contrast(replay(['a','c'],2), replay(['a','a','c'],1), 1))

    def test_sensor_effect_exposes_exact_readings_without_claiming_goal_progress(self):
        without, with_action = replay(['a'],2), replay(['a','b'],2)
        without['outcome']['public_diagnostics']={'switch':{'state':'off','samples':[0]},'stable':'same'}
        with_action['outcome']['public_diagnostics']={'switch':{'state':'on','samples':[1]},'stable':'same'}
        contrast=action_contrast(without,with_action,1)
        self.assertEqual(contrast['goal_deficit_reduction'],0)
        self.assertFalse(contrast['goal_deficit_reduction']>0)
        self.assertEqual(contrast['changed_public_sensors'],['switch'])
        self.assertEqual(contrast['sensor_changes'],{
            'switch':{'without':{'state':'off','samples':[0]},'with':{'state':'on','samples':[1]}}})
        without['outcome']['public_diagnostics']['switch']['samples'].append(5)
        with_action['outcome']['public_diagnostics']['switch']['state']='changed later'
        self.assertEqual(contrast['sensor_changes']['switch']['without']['samples'],[0])
        self.assertEqual(contrast['sensor_changes']['switch']['with']['state'],'on')

    def test_source_check_requires_positive_exact_evidence_at_requested_step(self):
        class Source:
            def check_citation(self,citation):return citation in ({'evidence_id':'E1'},{'evidence_id':'E2'})
            def citation_step(self,citation):return int(citation['evidence_id'][1:])
        test={'cards':['old','new'],'observable':'action returned a result','steps':[2]}
        raw={'verdict':'B','direct_conflict':True,'citations':[{'evidence_id':'E2'}],
             'predictions_follow_hypotheses':True,'same_observable':True,'relevant_to_responsibility':True}
        self.assertEqual(source_contrast_receipt(Source(),test,raw)['supported_card'],'new')
        self.assertEqual(source_contrast_receipt(Source(),test,dict(raw,citations=[{'evidence_id':'E1'}]))['status'],
                         'inconclusive')
        self.assertEqual(source_contrast_receipt(Source(),test,dict(raw,direct_conflict=False))['status'],
                         'inconclusive')
        for flag in ('predictions_follow_hypotheses','same_observable','relevant_to_responsibility'):
            result=source_contrast_receipt(Source(),test,dict(raw,reason='Test checks an unrelated property.',
                                                             **{flag:False}))
            self.assertEqual(result['status'],'non_discriminating_test')
            self.assertIs(result['feedback'][flag],False)
            self.assertEqual(result['feedback']['reason'],'Test checks an unrelated property.')
        missing=source_contrast_receipt(Source(),test,{'verdict':'inconclusive','reason':'The source is silent.'})
        self.assertEqual(missing['status'],'inconclusive')
        self.assertIsNone(missing['feedback']['relevant_to_responsibility'])
        self.assertEqual(missing['feedback']['reason'],'The source is silent.')

    def test_shared_discriminating_receipt_is_not_a_child_improvement(self):
        agent=object.__new__(ProgramAgent)
        row={'stage':'source_contrast','receipt':{'status':'source_supported_contrast',
             'supported_card':'new','observable':'tool response','citations':[{'evidence_id':'E2'}]}}
        agent.records=[row,dict(row)]
        self.assertEqual(agent.differential_contrasts(1,2),0)
        self.assertEqual(agent.differential_contrasts(0,2),1)
        self.assertTrue(evidence_program().task_depends_on_input())

    def test_source_prediction_packet_does_not_include_reserved_text(self):
        class Checkpoint:
            def evolution_view(self):
                return {'task':'Trace task','evidence':[{'id':'E3','step':2,'content':'RESERVED_RESULT'}],
                    'event_cards':[{'id':str(i),'step':i,'recorded_speaker':'agent',
                        'source_windows':[{'content':'RESERVED_RESULT' if i==2 else 'visible action'}]}
                         for i in range(3)]}
        packet=discovery_packet(Checkpoint(),{'agent':'agent','step':0,'selected_candidate_id':'0'},set())
        self.assertEqual(packet['reserved_steps'],[2])
        self.assertNotIn('RESERVED_RESULT',json.dumps(packet))
        self.assertEqual(discovery_packet(Checkpoint(),{'agent':'agent','step':0,'selected_candidate_id':'0'},{2})
                         ['reserved_steps'],[1])
        fixed=discovery_packet(Checkpoint(),{'agent':'agent','step':0,'selected_candidate_id':'0'},
                               {2},reserved_steps=[2])
        self.assertEqual(fixed['reserved_steps'],[])

    def test_reviser_sees_prior_hypothesis_without_other_reserved_raw_source(self):
        histories=[{'name':'Agent','content':text} for text in
                   ('visible source zero','visible source one','RESERVED_SOURCE_SECRET')]
        cards=[{'id':str(i),'agent':'Agent','recorded_speaker':'Agent','speaker_conflict':False,
                'step':i,'source_total_chars':len(h['content']),
                'source_windows':[{'offset':0,'content':h['content']}],'explanations':[]}
               for i,h in enumerate(histories)]
        payload={'task':'Task','event_cards':cards,'evidence':[],
                 'source_observations':[],'reference_task_answer':None}
        state=V28Checkpoint('fixture',original.make_request('fixture',payload))
        state.register_history(histories)
        decision={'agent':'Agent','step':0,'selected_candidate_id':'0',
                  'reason':'Earlier v28 hypothesis: the agent failed to check a dependency.',
                  'selected_event':{'source_step':0,'quote':'visible source zero'}}
        class Recorder:
            calls=0
            used_tokens=0
            def generate(self,request):
                self.calls+=1
                self.request=request
                return {'source':None}
        provider=Recorder()
        agent=ProgramAgent(provider,phase='diagnosis',checkpoint=state,decision=decision,
                           history=histories,evidence_feedback=True,host_paired_revisions=True)
        source='''def improve(ctx, api):
    return {"patch":None}
def revise(ctx, api):
    return api.ask("Fixture request",{"task":ctx["task_input"],"incumbent":ctx["incumbent"],"trials":ctx["trials"]})
'''
        result,_,_=agent.invoke(ImprovementProgram(source),'revise',agent.context(),'fixture')
        self.assertNotIn('error',result)
        self.assertNotIn('RESERVED_SOURCE_SECRET',json.dumps(provider.request))
        self.assertIn(decision['reason'],json.dumps(provider.request))
        task=json.loads(provider.request['messages'][1]['content'])['task']
        self.assertEqual(task['current_decision']['selected_event'],decision['selected_event'])
        self.assertIn('not a verified source fact',task['current_decision_status'])
        self.assertIn('Upstream v28 may already have read the entire trace',task['verification_source_scope'])
        self.assertEqual(agent.source_verification_steps,[2])

    def test_longer_trace_reserves_two_steps_and_keeps_a_challenger_visible(self):
        class Checkpoint:
            def evolution_view(self):
                return {'task':'Trace task','evidence':[],
                        'event_cards':[{'id':str(i),'step':i,'recorded_speaker':'agent',
                            'source_windows':[{'content':f'action {i}'}]} for i in range(5)]}
        packet=discovery_packet(Checkpoint(),{'agent':'agent','step':0,'selected_candidate_id':'0'},set())
        self.assertEqual(packet['reserved_steps'],[3,4])
        self.assertEqual([c['step'] for c in packet['discovery_windows']],[0,1,2])
        after=discovery_packet(Checkpoint(),{'agent':'agent','step':0,'selected_candidate_id':'0'},
                               {4},reserved_steps=packet['reserved_steps'])
        self.assertEqual(after['reserved_steps'],[3])

    def test_seen_exact_source_cannot_earn_new_contrast_credit(self):
        class Source:
            def check_citation(self,c):return c in ({'evidence_id':'E2'},{'card_id':'card','quote':'same observed fact'})
            def citation_step(self,c):return 2
            def view(self):return {'evidence':[{'id':'E2','step':2,'content':'same observed fact'}]}
        test={'cards':['old','new'],'observable':'a tool returned a value','steps':[2]}
        raw={'verdict':'B','direct_conflict':True,'predictions_follow_hypotheses':True,
             'same_observable':True,'relevant_to_responsibility':True,'citations':[{'evidence_id':'E2'}]}
        discovery={'discovery_windows':[{'windows':[{'content':'earlier text with same observed fact here'}]}]}
        receipt=source_contrast_receipt(Source(),test,raw,discovery)
        self.assertEqual(receipt['status'],'already_observed')
        self.assertIsNone(source_signal(receipt))
        first=source_contrast_receipt(Source(),test,raw,{'evidence':[]})
        alternate=source_contrast_receipt(Source(),dict(test,observable='another phrasing'),dict(
            raw,citations=[{'card_id':'card','quote':'same observed fact'}]),{'evidence':[]})
        self.assertEqual(source_signal(first),source_signal(alternate))

    def test_source_already_quoted_in_prior_hypothesis_is_not_new_evidence(self):
        class Source:
            def check_citation(self,c):return c=={'evidence_id':'E2'}
            def citation_step(self,c):return 2
            def view(self):return {'evidence':[{'id':'E2','step':2,'content':'same observed fact'}]}
        test={'cards':['old','new'],'observable':'a tool returned a value','steps':[2]}
        raw={'verdict':'B','direct_conflict':True,'predictions_follow_hypotheses':True,
             'same_observable':True,'relevant_to_responsibility':True,'citations':[{'evidence_id':'E2'}]}
        for prior in ({'reason':'Earlier v28 reason says: same observed fact'},
                      {'reason':'A fallible explanation','selected_event':{'quote':'same observed fact'}},
                      {'selected_event':{'nested':[{'text':'same observed fact'},'same observed fact']}}):
            with self.subTest(prior=prior):
                receipt=source_contrast_receipt(Source(),test,raw,{'current_decision':prior,'evidence':[]})
                self.assertEqual(receipt['status'],'already_observed')
                self.assertIsNone(source_signal(receipt))

    def test_source_signal_ignores_wording_citation_order_and_repetition(self):
        receipt={'status':'source_supported_contrast','supported_card':'B','hypothesis_cards':['A','B'],
                 'observable':'one phrasing','source_evidence':[{'step':2,'quote':'observed one'},
                                                               {'step':3,'quote':'observed two'}]}
        other=dict(receipt,observable='a paraphrase',hypothesis_cards=['B','A'],
                   source_evidence=list(reversed(receipt['source_evidence']))+[receipt['source_evidence'][0]])
        self.assertEqual(source_signal(receipt),source_signal(other))

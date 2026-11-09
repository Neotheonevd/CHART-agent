import copy
import json
import unittest
from test_v28_attachment import fixture,patch,quote


class SourceRegistryTests(unittest.TestCase):
    def test_coverage_packet_can_enter_original_comparison_without_rewriting_source(self):
        from v28_rsi.coverage_program_seed import coverage_program
        from v28_rsi.program_agent import ProgramAgent
        state,cards=fixture(); legacy=state.legacy_request(); card=cards[0]
        history=[{'name':'FixtureAgent','content':f'Registered original event {i}.'}
                 for i in range(max(c['step'] for c in state.view()['event_cards'])+4)]
        state.register_history(history)
        decision={'agent':card['agent'],'step':card['step'],'selected_candidate_id':card['id'],
                  'selected_event':{'source_step':card['step'],'quote':quote(card)},'reason':'Fixture incumbent.'}

        class Model:
            calls=0
            def generate(self,request):
                self.calls+=1
                payload=json.loads(request['messages'][1]['content'])
                if 'prospects' in payload:
                    self.target=payload['prospects'][0]['card']
                    return {'patch':patch(self.target)}
                self.comparison=payload
                return decision

        model=Model()
        agent=ProgramAgent(model,phase='diagnosis',checkpoint=state,decision=decision,history=history,
                           host_paired_revisions=True)
        agent.records=[{'stage':'method_checkpoint'},{'stage':'method_checkpoint'}]
        program=coverage_program()
        receipt,_,_=agent.invoke(program,'improve',agent.context(),'fixture_coverage')
        self.assertNotIn('error',receipt)
        self.assertNotIn(model.target['id'],{c['id'] for c in state.view()['event_cards']})
        self.assertTrue(any(c['source_card_id']==model.target['id'] for c in model.comparison['candidates']))
        self.assertEqual(agent.checkpoint.legacy_request(),legacy)

    def test_new_candidate_is_copied_from_registered_original_without_changing_legacy(self):
        state,_=fixture();legacy=state.legacy_request()
        history=[{'name':'RegisteredAgent','content':'This is an immutable newly available source event.'}]
        state.register_history(history)
        card=state.evolution_view()['available_original_events'][0]
        hypothesis=patch(card);hypothesis['premises'][0]['citations'][0]['quote']='immutable'
        state.append_explanation(hypothesis,operator_hash='op',parent_u_hash='u')
        state.verify_invariants()
        self.assertEqual(state.legacy_request(),legacy)
        self.assertTrue(any(x['source_card_id']==card['id'] for x in state.view()['candidates']))
        state._registry[card['id']]['source_windows'][0]['content']='modified'
        with self.assertRaises(ValueError):state.verify_invariants()

    def test_harmless_note_does_not_change_explanation_semantics(self):
        state,cards=fixture();other=state.clone();a=patch(cards[0]);b=copy.deepcopy(a);b['reason']='extra model commentary'
        state.append_explanation(a,operator_hash='op',parent_u_hash='u')
        other.append_explanation(b,operator_hash='op',parent_u_hash='u')
        self.assertEqual(state.comparison_request(),other.comparison_request())

    def test_native_evidence_id_reaches_unchanged_v28_candidate_premise(self):
        state,cards=fixture();card=cards[0]
        evidence=next(e for e in state.view()['evidence'] if e['step']==card['step'])
        hypothesis=patch(card);hypothesis['premises'][0]['citations']=[{'evidence_id':evidence['id']}]
        before=state.hash
        forged=copy.deepcopy(hypothesis);forged['premises'][0]['citations']=[{'evidence_id':'UNREGISTERED'}]
        with self.assertRaises(ValueError):state.append_explanation(forged,operator_hash='op',parent_u_hash='u')
        self.assertEqual(before,state.hash)
        state.append_explanation(hypothesis,operator_hash='op',parent_u_hash='u')
        candidate=next(c for c in state.view()['candidates'] if c['origin']=='rsi_evolution')
        self.assertIn(evidence['id'],candidate['decisive_premises'][0]['evidence_ids'])


if __name__=='__main__':unittest.main()

import copy
import json
import re
import unittest
from pathlib import Path

from v28_rsi.core import V28Checkpoint, canonical, original
from v28_rsi.evolution import (EXPLANATION_SYSTEM, OPERATOR_SYSTEM, REVIEW_SYSTEM,
                               U_REVISION_SYSTEM, V28EvolutionSession)

ROOT=Path(__file__).resolve().parents[1]
ROWS=json.loads((ROOT/'data/original_requests.json').read_text(encoding='utf-8'))['requests']


def fixture():
    row=ROWS[0];state=V28Checkpoint(row['case'],row['request'])
    cards=[];steps=set()
    for card in state.view()['event_cards']:
        if card['step'] not in steps and any(w['content'] for w in card['source_windows']):
            cards.append(card);steps.add(card['step'])
    return state,cards[:2]


def quote(card):
    text=next(w['content'] for w in card['source_windows'] if w['content'])
    return re.search(r'\w{3,}',text).group()


def patch(card,improved=False):
    return {'card_id':card['id'],'action':'improved engineering hypothesis' if improved else 'ordinary engineering hypothesis',
            'failure_influence':'A test hypothesis for engineering verification, not benchmark correctness.',
            'responsibility_boundary':'Source-grounded contrast with the alternative event.',
            'premises':[{'conclusion':'A distinct premise for the fixture','warrant':'Original registered source is anchored.',
                         'status':'unknown','citations':[{'card_id':card['id'],'quote':quote(card)}]}]}


class ScriptedProvider:
    """Engineering-only protocol fixture; never an empirical RSI result."""
    def __init__(self,cards):self.cards=cards;self.requests=[]

    def generate(self,request):
        self.requests.append(copy.deepcopy(request))
        system=request['messages'][0]['content'];data=json.loads(request['messages'][1]['content'])
        if system==original.SYSTEM:
            improved=any(c['origin']=='rsi_evolution' and c['error_claim'].startswith('improved') for c in data['candidates'])
            card=self.cards[int(improved)]
            return {'agent':card['recorded_speaker'] or card['agent'],'step':card['step'],'selected_candidate_id':card['id'],
                    'selected_event':{'source_step':card['step'],'quote':quote(card)},'reason':'Fixture RETAIN/REVISE decision.'}
        if system==OPERATOR_SYSTEM:
            improved='improved generator' in data['current_U']['instruction']
            return {'instruction':'Apply improved engineering contrast' if improved else 'Apply ordinary engineering contrast','reason':'fixture operator'}
        if system==EXPLANATION_SYSTEM:
            improved='improved' in data['operator']['instruction']
            already=any(c['origin']=='rsi_evolution' and c['error_claim'].startswith('improved') for c in data['v28_checkpoint']['candidates'])
            return {'patch':None if already else patch(self.cards[int(improved)],improved),'reason':'fixture append'}
        if system==U_REVISION_SYSTEM:
            return {'instruction':'Use an improved generator that tests a different separating premise before generating a later explanation.','reason':'fixture repeated operator failed'}
        if system==REVIEW_SYSTEM:
            winners=[label for label,value in data['outputs'].items() if value['step']==self.cards[1]['step']]
            preference=winners[0] if len(winners)==1 else 'tie'
            return {'preferred':preference,'reason':'Scripted engineering comparison, no gold used.',
                    'citations':[{'card_id':self.cards[1]['id'],'quote':quote(self.cards[1])}] if preference!='tie' else []}
        raise AssertionError('Unexpected replacement comparator')


class AttachmentTests(unittest.TestCase):
    def test_original_v28_request_reproduced_on_all_184_frozen_cases(self):
        for row in ROWS:
            with self.subTest(case=row['case']):
                checkpoint=V28Checkpoint(row['case'],row['request'])
                self.assertEqual(canonical(checkpoint.comparison_request()),canonical(row['request']))
                self.assertEqual(checkpoint.legacy_request(),row['request'])

    def test_extension_appends_and_original_v28_builds_the_new_candidate(self):
        state,cards=fixture();before=state.legacy_request();old=state.view()
        state.append_explanation(patch(cards[1]),operator_hash='operator',parent_u_hash='program')
        after=json.loads(state.comparison_request()['messages'][1]['content'])
        new=next(c for c in after['candidates'] if c['origin']=='rsi_evolution')
        self.assertEqual(new['source_card_id'],cards[1]['id'])
        self.assertEqual(new['error_claim'],'ordinary engineering hypothesis')
        self.assertEqual(state.legacy_request(),before)
        for card in old['event_cards']:
            current=next(c for c in after['event_cards'] if c['id']==card['id'])
            self.assertEqual(current['source_windows'],card['source_windows'])
            self.assertEqual(current['explanations'][:len(card['explanations'])],card['explanations'])

    def test_source_rewrite_and_fabricated_evidence_are_blocked_atomically(self):
        state,cards=fixture();before=state.hash
        forged=patch(cards[1]);forged['source_windows']=[]
        with self.assertRaises(ValueError):state.append_explanation(forged,operator_hash='x',parent_u_hash='u')
        forged=patch(cards[1]);forged['premises'][0]['citations'][0]['quote']='NONEXISTENT_SOURCE_7e13982a'
        with self.assertRaises(ValueError):state.append_explanation(forged,operator_hash='x',parent_u_hash='u')
        self.assertEqual(state.hash,before)

    def test_legacy_mode_is_one_original_comparison_and_no_new_framework(self):
        state,cards=fixture();provider=ScriptedProvider(cards)
        result=V28EvolutionSession(state,provider,mode='legacy').run()
        self.assertEqual(result['calls'],1)
        self.assertEqual(result['records'][0]['request'],state.legacy_request())
        self.assertEqual(result['u_version'],0)

    def test_U_revision_changes_a_later_operator_and_original_v28_remains_comparator(self):
        state,cards=fixture();provider=ScriptedProvider(cards)
        result=V28EvolutionSession(state,provider,mode='rsi',max_calls=24,max_rounds=3).run()
        self.assertEqual(result['u_version'],1)
        self.assertTrue(result['adopted_u_used_in_later_live_generation'])
        self.assertEqual(result['decision']['step'],cards[1]['step'])
        self.assertTrue(result['source_and_initial_explanations_preserved'])
        comparisons=[r for r in result['records'] if r['stage']=='original_v28_comparison']
        self.assertTrue(all(r['request']['messages'][0]['content']==original.SYSTEM for r in comparisons))
        self.assertFalse(result['empirical_rsi_gain_demonstrated'])

    def test_fixed_U_keeps_same_original_core_but_cannot_self_modify(self):
        state,cards=fixture()
        result=V28EvolutionSession(state,ScriptedProvider(cards),mode='fixed_u',max_calls=24,max_rounds=3).run()
        self.assertEqual(result['u_version'],0)
        self.assertFalse(any(r['stage']=='U_self_revision' for r in result['records']))


if __name__=='__main__':unittest.main()

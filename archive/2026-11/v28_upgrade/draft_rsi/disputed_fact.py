"""Bind a predeclared attribution dispute to actual source reads."""
import copy

from draft_rsi.source_actions import edit
from v28_rsi.core import digest

KINDS=('origin','precondition','independent')


def migrate(actions):
    return {kind:copy.deepcopy(actions) for kind in KINDS}


def revise(parent,raw):
    if not isinstance(raw,dict) or set(raw)!={'base_hash','kind','actions'} or raw['base_hash']!=digest(parent):
        raise ValueError('Edit must identify the exact disputed-fact program')
    kind=raw['kind']
    if kind not in KINDS:
        raise ValueError('Unknown type of factual dispute')
    child=copy.deepcopy(parent)
    child[kind]=edit(parent[kind],{'base_hash':digest(parent[kind]),'actions':raw['actions']})
    return child


def validate_dispute(raw,cards):
    if not isinstance(raw,dict) or set(raw)!={'dispute'}:
        raise ValueError('Expected exactly one dispute envelope')
    fact=raw['dispute']
    if fact is None:
        return None
    fields={'kind','incumbent_explanation','alternative_explanation','observable',
        'incumbent_prediction','alternative_prediction','search_term','pivot'}
    if not isinstance(fact,dict) or set(fact)!=fields or fact['kind'] not in KINDS:
        raise ValueError('Missing structured factual dispute')
    for key in fields-{'kind','pivot'}:
        limit=160 if key=='search_term' else 600
        if not isinstance(fact[key],str) or not 1<=len(fact[key].strip())<=limit:
            raise ValueError('Unbounded factual claim or empty search term')
    if type(fact['pivot']) is not int or fact['pivot'] not in cards:
        raise ValueError('Search pivot must identify an original event')
    if fact['incumbent_prediction'].strip().casefold()==fact['alternative_prediction'].strip().casefold():
        raise ValueError('The two explanations make the same prediction')
    return fact


def requests_for_fact(fact,actions):
    return {'reads':[{'op':node['op'],'step':fact['pivot'],'query':fact['search_term']} for node in actions]}


def resolve(raw,reads,spans):
    if not isinstance(raw,dict) or raw.get('verdict') not in ('incumbent','alternative','inconclusive'):
        raise ValueError('Expected explicit source comparison verdict')
    verdict=raw['verdict']
    if verdict=='inconclusive':
        return verdict,None
    fields={'verdict','witness_span','commitment_span','action','effect','boundary'}
    if set(raw)!=fields:
        raise ValueError('An evidence verdict needs concrete source anchors and an explanation')
    observed={r['handle'] for r in reads if r['status']=='read'}
    witness,own=raw['witness_span'],raw['commitment_span']
    if witness not in observed or own not in spans or spans[witness]==spans[own]:
        raise ValueError('Verdict must cite a fresh read and a distinct commitment span')
    for key in ('action','effect','boundary'):
        if not isinstance(raw[key],str) or not 1<=len(raw[key].strip())<=1200:
            raise ValueError('Incomplete causal explanation')
    return verdict,{'event_span':own,'witness_span':witness,
        'action':raw['action'],'effect':raw['effect'],'boundary':raw['boundary']}

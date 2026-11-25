from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

EXPECTED_CORE_SHA256='6cbd44d65c56c752404a33aca1a2b8472648c57cba3974aee5687a1f28d69014'
_source=Path(__file__).resolve().parent/'_vendor/candidate_v28.py'
if hashlib.sha256(_source.read_bytes()).hexdigest()!=EXPECTED_CORE_SHA256:
    raise RuntimeError('Original v28 core changed; do not silently redefine the baseline')
from ._vendor import candidate_v28 as original


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


FORBIDDEN_GOLD={'mistake_agent','mistake_step','mistake_reason','ground_truth','accepted_predictions'}


def reject_gold(value):
    if isinstance(value,dict):
        if set(value)&FORBIDDEN_GOLD:raise ValueError('Attribution labels cannot enter v28 inference state')
        for item in value.values():reject_gold(item)
    elif isinstance(value,list):
        for item in value:reject_gold(item)


def immutable_source(payload):
    return {'shared':{k:copy.deepcopy(v) for k,v in payload.items() if k not in {'event_cards','candidates','note'}},
            'cards':[{k:copy.deepcopy(v) for k,v in card.items() if k!='explanations'} for card in payload['event_cards']]}


class V28Checkpoint:
    """The original evidence, explanations and comparison are the starting state.

    The only initial extension operation is APPEND an evidence-grounded
    explanation to an existing event card. Original facts and explanations are
    immutable; v28 itself still creates and compares the resulting candidates.
    """
    def __init__(self,case_id,request):
        self.case_id=case_id
        self._original_request=copy.deepcopy(request)
        self._payload=json.loads(request['messages'][1]['content'])
        reject_gold(self._payload)
        if request['messages'][0]['content']!=original.SYSTEM:
            raise ValueError('Request does not use the original v28 comparison policy')
        self._source_hash=digest(immutable_source(self._payload))
        self.revisions=[]
        self._registry={}
        self._registry_hash=digest(self._registry)

    def register_history(self,history):
        """Register immutable public originals, never an attribution proposal."""
        if self.revisions or self._registry:raise ValueError('Sources must be registered once before evolution')
        from ._vendor.corex_anchor_v2 import norm_name, source_windows
        for step,event in enumerate(history):
            agent=norm_name(event.get('name') or event.get('role') or 'unknown')
            cid='H'+hashlib.sha256(f'{agent.casefold()}\0{step}'.encode()).hexdigest()[:10]
            self._registry[cid]={'id':cid,'agent':agent,'step':step,'recorded_speaker':agent,'speaker_conflict':False,
                'source_total_chars':len(event['content']),'source_windows':source_windows(event['content'],[])}
        self._registry_hash=digest(self._registry)

    def evolution_view(self):
        value=self.view()
        if self._registry:
            value['available_original_events']=[copy.deepcopy(c) for c in self._registry.values()
                                               if c['id'] not in {x['id'] for x in self._payload['event_cards']}]
        return value

    def clone(self):
        return copy.deepcopy(self)

    def view(self):
        value=copy.deepcopy(self._payload)
        value['candidates']=original._build_candidates(self.case_id,value)
        return value

    @property
    def hash(self):
        return digest({'case':self.case_id,'payload':self._payload,'revisions':self.revisions})

    def legacy_request(self):
        """Original v28, with no outer evolution or RSI: exact frozen request."""
        return copy.deepcopy(self._original_request)

    def comparison_request(self):
        self.verify_invariants()
        request=original.make_request(self.case_id,copy.deepcopy(self._payload))
        if request['messages'][0]['content']!=self._original_request['messages'][0]['content']:
            raise AssertionError('The v28 comparison rules were changed')
        if {k:v for k,v in request.items() if k!='messages'}!={k:v for k,v in self._original_request.items() if k!='messages'}:
            raise AssertionError('The v28 model configuration was changed')
        return request

    def verify_invariants(self):
        reject_gold(self._payload)
        initial=json.loads(self._original_request['messages'][1]['content'])
        n=len(initial['event_cards'])
        prefix=copy.deepcopy(self._payload);prefix['event_cards']=prefix['event_cards'][:n]
        if digest(immutable_source(prefix))!=self._source_hash:
            raise ValueError('Original v28 facts/source cards cannot be rewritten by U')
        if digest(self._registry)!=self._registry_hash:raise ValueError('Public source registry was rewritten')
        for card in self._payload['event_cards'][n:]:
            if {k:v for k,v in card.items() if k!='explanations'}!=self._registry.get(card['id']):
                raise ValueError('New event must be an exact registered original source')
        for old,current in zip(initial['event_cards'],self._payload['event_cards']):
            old_ex=old.get('explanations',[])
            if current.get('explanations',[])[:len(old_ex)]!=old_ex:
                raise ValueError('Original v28 explanations cannot be deleted or overwritten')

    def check_citation(self,citation):
        if isinstance(citation,dict) and set(citation)=={'evidence_id'}:
            entry=next((e for e in self._payload.get('evidence',[]) if e.get('id')==citation['evidence_id']),None)
            return entry is not None and isinstance(entry.get('content'),str) and bool(entry['content']) and type(entry.get('step')) is int
        if not isinstance(citation,dict) or set(citation)!={'card_id','quote'}:
            return False
        quote=citation['quote']
        if not isinstance(quote,str) or not 0<len(quote)<=1200:return False
        card=next((c for c in self._payload['event_cards'] if c['id']==citation['card_id']),None) or self._registry.get(citation['card_id'])
        return card is not None and any(quote in w.get('content','') for w in card['source_windows'])

    def citation_step(self,citation):
        if not self.check_citation(citation):raise ValueError('Unregistered citation')
        if 'evidence_id' in citation:
            return next(e['step'] for e in self._payload['evidence'] if e.get('id')==citation['evidence_id'])
        card=next((c for c in self._payload['event_cards'] if c['id']==citation['card_id']),None) or self._registry[citation['card_id']]
        return card['step']

    def native_evidence_ids(self,citation):
        if 'evidence_id' in citation:return [citation['evidence_id']]
        return [e['id'] for e in self._payload.get('evidence',[]) if e.get('step')==self.citation_step(citation)
                and citation['quote'] in e.get('content','')]

    def append_explanation(self,patch,*,operator_hash,parent_u_hash):
        allowed={'card_id','action','failure_influence','responsibility_boundary','premises'}
        if not isinstance(patch,dict) or not allowed<=set(patch) or set(patch)-allowed-{'reason','failure_influence_note'}:
            raise ValueError('Appended explanation requires card_id/action/failure_influence/responsibility_boundary/premises; original fields cannot be edited')
        patch={k:copy.deepcopy(v) for k,v in patch.items() if k in allowed}
        card=next((c for c in self._payload['event_cards'] if c['id']==patch['card_id']),None)
        added=card is None
        if added:card=copy.deepcopy(self._registry.get(patch['card_id']))
        if card is None:raise ValueError('Evolution must target an original source event')
        for field in ('action','failure_influence','responsibility_boundary'):
            if not isinstance(patch[field],str) or not 1<=len(patch[field])<=4000:
                raise ValueError('A bounded error, failure link and responsibility boundary are required')
        if not isinstance(patch['premises'],list) or not 1<=len(patch['premises'])<=6:
            raise ValueError('Bounded decisive premises required')
        claims=[];anchors=[]
        for p in patch['premises']:
            if set(p)!={'conclusion','warrant','status','citations'} or p['status'] not in {'supported','unknown','contradicted'}:
                raise ValueError('Decisive premise schema mismatch')
            if not p['conclusion'] or not p['warrant']:raise ValueError('Missing decisive premise')
            if not isinstance(p['citations'],list) or not 1<=len(p['citations'])<=6 or not all(self.check_citation(c) for c in p['citations']):
                raise ValueError('Premise citations must match unchanged original source windows')
            anchors.extend(p['citations'])
            claims.append({'conclusion':p['conclusion'],'warrant':p['warrant'],'status':p['status'],
                           'evidence_ids':list(dict.fromkeys(eid for c in p['citations'] for eid in self.native_evidence_ids(c))),
                           'source_citations':copy.deepcopy(p['citations'])})
        if not any(self.citation_step(c)==card['step'] for c in anchors):
            raise ValueError('The proposed erroneous action needs its own source anchor')
        if any(r['patch']==patch for r in self.revisions):raise ValueError('Repeated explanation is not a new evolution')
        explanation={k:copy.deepcopy(patch[k]) for k in ('action','failure_influence','responsibility_boundary')}
        explanation.update(origin='rsi_evolution',claims=claims,
                           evolution_provenance={'operator_hash':operator_hash,'parent_u_hash':parent_u_hash})
        # Validate all fields first, then commit atomically.
        card.setdefault('explanations',[]).append(explanation)
        if added:self._payload['event_cards'].append(card)
        self.revisions.append({'patch':copy.deepcopy(patch),'operator_hash':operator_hash,'parent_u_hash':parent_u_hash})
        self.verify_invariants()

    def validate_decision(self,value,*,require_quote=True):
        if not isinstance(value,dict) or not {'agent','step','selected_candidate_id','selected_event','reason'}<=set(value):
            raise ValueError('Expected the original v28 output protocol')
        card=next((c for c in self._payload['event_cards'] if c['id']==value['selected_candidate_id']),None)
        if card is None or type(value['step']) is not int or value['step']!=card['step']:
            raise ValueError('Selected v28 event card and original step do not match')
        se=value['selected_event']
        if require_quote and (not isinstance(se,dict) or se.get('source_step')!=value['step'] or not self.check_citation({'card_id':card['id'],'quote':se.get('quote')})):
            raise ValueError('Selected event lacks an exact original source quote')
        agents={c.get('agent') for c in self._payload['event_cards']}|{c.get('recorded_speaker') for c in self._payload['event_cards']}
        if value['agent'] not in agents or not isinstance(value['reason'],str) or not value['reason']:
            raise ValueError('Attribution must use a recorded v28 agent and a responsibility reason')
        return copy.deepcopy(value)

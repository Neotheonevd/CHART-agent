"""Bounded executable investigation actions on immutable original traces."""
import copy
import json
import re

from draft_rsi.reader_relation import SEED, source_packet, terms
from v28_rsi._vendor import candidate_v28 as _vendor_candidate
from v28_rsi.core import V28Checkpoint, digest

OPS=('failure_backtrace','tool_precondition','read_original')
ANCHORS=('requested','failure','incumbent')
INITIAL=[{'op':op,'anchor':'requested','scope':'full','required':False} for op in OPS]
READ_LIMIT=3
WINDOW=550
TOOL=re.compile(r'\b(tool|function|call|argument|parameter|input|output|returned|result|error|command)\b',re.I)


def edit(parent,raw):
    if not isinstance(raw,dict) or set(raw)!={'base_hash','actions'} or raw['base_hash']!=digest(parent):
        raise ValueError('Action edit must name the exact executable ancestor')
    actions=raw['actions']
    if not isinstance(actions,list) or not 1<=len(actions)<=READ_LIMIT:
        raise ValueError('Require one to three action instructions')
    for node in actions:
        if (not isinstance(node,dict) or set(node)!={'op','anchor','scope','required'}
                or node['op'] not in OPS or node['anchor'] not in ANCHORS
                or node['scope'] not in ('local','full') or type(node['required']) is not bool):
            raise ValueError('Unknown executable action or invalid parameters')
    if len({node['op'] for node in actions})!=len(actions) or actions==parent:
        raise ValueError('Unique actions and a real behavior change are required')
    return copy.deepcopy(actions)


class ReadCheckpoint(V28Checkpoint):
    def __init__(self,case,request,history):
        super().__init__(case,request)
        self.register_history(history)
        self._read_sources=[]
        self._offered_cards=[]

    def record_read(self,card_id,step,offset,text,original):
        if not text or original[offset:offset+len(text)]!=text:
            raise ValueError('Read must be a contiguous original source window')
        value={'card_id':card_id,'step':step,'offset':offset,'quote':text}
        self._read_sources.append(value)
        return {'card_id':card_id,'quote':text}

    def offer_original_event(self, card_id):
        """Expose an immutable source card as a hypothesis without an invented explanation."""
        if any(c['id'] == card_id for c in self._payload['event_cards']):
            return False
        card = self._registry.get(card_id)
        if card is None:
            return False
        self._payload['event_cards'].append(copy.deepcopy(card))
        self.verify_invariants()
        self._offered_cards.append(card_id)
        return True

    def check_citation(self,citation):
        if super().check_citation(citation):
            return True
        return (isinstance(citation,dict) and set(citation)=={'card_id','quote'}
            and isinstance(citation['quote'],str) and 0<len(citation['quote'])<=1200
            and any(citation['card_id']==r['card_id'] and citation['quote'] in r['quote']
                for r in self._read_sources))

    def view(self):
        """v28 candidate pool plus a speaker-conflict revision candidate for EVERY
        event_card whose claimed agent contradicts its recorded speaker (not just
        the prior card), deduplicated against existing candidates by (step, agent).

        The frozen vendor's _build_candidates only emits _conflict_revision_candidate
        for the prior card; that suppresses the corrected (step, recorded_speaker)
        attribution whenever the conflicting card is not the prior. This override
        closes that gap without editing the sealed vendor source.
        """
        value = super().view()
        existing = set()
        candidates = list(value.get('candidates', []))
        for c in candidates:
            existing.add((c.get('step'), c.get('agent')))
        # Only a genuine, well-formed conflict card can yield a revision candidate.
        # The frozen builder only ever feeds _conflict_revision_candidate the prior
        # card (which _find_prior guarantees is well-formed: it has a reader_judger
        # explanation, hence iterable explanations/source_windows and a string
        # agent != recorded_speaker). Widening the gate to EVERY speaker_conflict
        # card must NOT hand it a card whose schema the frozen generator never
        # exercises (e.g. an explanations-less conflict card whose claim helpers
        # _windows_claim/_evidence_quotes would then dereference). A degenerate card
        # here raises inside start()/evolution_view() BEFORE run_case's try block,
        # erroring every case with zero learning calls.
        for card in self._payload.get('event_cards', []):
            if not card.get('speaker_conflict'):
                continue
            step = card.get('step')
            agent = card.get('agent')
            recorded = card.get('recorded_speaker')
            if not isinstance(step, int) or not isinstance(agent, str) \
                    or not isinstance(recorded, str) or agent == recorded:
                continue
            if not isinstance(card.get('explanations'), list) \
                    or not isinstance(card.get('source_windows'), list):
                continue
            candidate = _vendor_candidate._conflict_revision_candidate(self.case_id, card)
            key = (candidate.get('step'), candidate.get('agent'))
            if key in existing:
                continue
            existing.add(key)
            candidates.append(candidate)
        # Widen from the FULL registered trace (available_original_events), not
        # merely the 4 sampled event_cards. Every originally registered source
        # event (self._registry, populated by register_history) is a reachable
        # (step, recorded_speaker) attribution: its recorded speaker IS the
        # step's actual agent, and the 4-card sample suppresses every step it
        # does not carry. For each such original event we derive a base candidate
        # with neutral, explanation-less provenance so the (step, agent) enters
        # the candidate pool without fabricating an error claim the source does
        # not supply. Deduplicated by (step, agent) against the frozen candidates
        # and the speaker-conflict revisions above.
        for cid in sorted(self._registry):
            card = self._registry[cid]
            step = card.get('step')
            agent = card.get('agent')
            if not isinstance(step, int) or not isinstance(agent, str) or not agent:
                continue
            if (step, agent) in existing:
                continue
            candidate = _vendor_candidate._base_candidate(
                self.case_id, card, {}, 'original_source', 0)
            key = (candidate.get('step'), candidate.get('agent'))
            if key in existing:
                continue
            existing.add(key)
            candidates.append(candidate)
        # Deterministic order identical to the frozen builder: by step then label hash.
        candidates.sort(key=lambda c: (c.get('step', 0), c.get('label', '')))
        for i, c in enumerate(candidates):
            c['label'] = 'C%d' % (i + 1)
        value['candidates'] = candidates
        return value

    def comparison_request(self):
        request=super().comparison_request()
        if self._read_sources or self._offered_cards:
            user=json.loads(request['messages'][1]['content'])
            if self._read_sources:
                user['original_tool_reads']=copy.deepcopy(self._read_sources)
            for card_id in self._offered_cards:
                card=self._registry[card_id]
                candidates=user['candidates']
                if any(c['step']==card['step'] and c['agent']==card['agent'] for c in candidates):
                    continue
                candidate=_vendor_candidate._base_candidate(self.case_id,card,{},'original_source',0)
                candidates.append(dict(candidate,label=f'C{len(candidates)+1}'))
            request['messages'][1]['content']=json.dumps(user,ensure_ascii=False)
        return request


def start(case,request,public,incumbent,actions):
    _,packet,spans=source_packet(case,request,public,incumbent,SEED)
    checkpoint=ReadCheckpoint(case,request,public['history'])
    view=checkpoint.evolution_view()
    cards={}
    for card in view['event_cards']+view.get('available_original_events',[]):
        prior=cards.get(card['step'])
        if prior is None or (prior['agent']!=prior['recorded_speaker'] and card['agent']==card['recorded_speaker']):
            cards[card['step']]=card
    packet['investigation_program']=copy.deepcopy(actions)
    packet['step_catalog']=[{'step':step,'speaker':card['recorded_speaker']}
        for step,card in sorted(cards.items())]
    return checkpoint,packet,spans,cards


def separating_terms(incumbent_prediction,alternative_prediction):
    """Distinguishing tokens that separate the two pre-declared, mutually-exclusive
    observation-predicates: the symmetric difference of their significant terms.

    A source window whose content engages these tokens (present in exactly ONE of the
    two predictions) is the separating window -- the content that can actually
    discriminate incumbent_prediction from alternative_prediction. This is the probe
    execute_reads composes into the read-selection query so a read targets the
    separating window rather than merely a topically-overlapping one.
    """
    if not isinstance(incumbent_prediction,str) or not isinstance(alternative_prediction,str):
        return set()
    return terms(incumbent_prediction) ^ terms(alternative_prediction)


def _separating_query(base,raw):
    """Compose the read-selection query: the distinguishing (separating) tokens lead,
    followed by the case's own search term -- all within the frozen 160-char bound.

    The search term is ALWAYS retained intact (the entailment fallback in
    relation_experiment keys on it appearing verbatim in an observed read), so the
    distinguishing tokens only add separating ranking and never displace the
    case's observable probe. When no distinction can be derived (no predicates
    carried, or their significant terms are identical) `base` is returned unchanged,
    preserving the prior topical read-selection behavior exactly.
    """
    inc = raw.get('incumbent_prediction') if isinstance(raw,dict) else None
    alt = raw.get('alternative_prediction') if isinstance(raw,dict) else None
    diff = separating_terms(inc, alt)
    if not diff:
        return base
    prefix = []
    for t in sorted(diff):
        trial = ' '.join(prefix + [t] + ([base] if base else []))
        if len(trial) > 160:
            break
        prefix.append(t)
    if not prefix:
        return base
    return ' '.join(prefix + ([base] if base else []))


def choose_step(op,pivot,query,history,scope,used, *, excluded=()):
    if op=='read_original':
        return pivot if pivot not in excluded else None
    before=range(max(0,pivot-6) if scope=='local' else 0,pivot)
    # `query` is the separating probe composed by execute_reads: the distinguishing
    # tokens (symmetric difference of the two predictions) lead, then the search term.
    # overlap below is therefore the separating-content ranking term.
    q=terms(query)
    def score(i):
        content=history[i]['content']
        overlap=len(terms(content)&q)
        literal=int(bool(query) and query.casefold() in content.casefold())
        tool=int(bool(TOOL.search(content))) if op=='tool_precondition' else 0
        return (literal,overlap+2*tool,int(i not in used),i)
    candidates=[step for step in before if step not in excluded]
    return max(candidates,key=score) if candidates else None


def extract(text,query):
    if len(text)<=WINDOW:
        return 0,text
    # `query` carries the separating probe (distinguishing terms first): the window is
    # centered on the line that engages the most distinguishing tokens.
    q=terms(query)
    lines=list(re.finditer(r'[^\n]+',text))
    matched=max(lines,key=lambda m:len(terms(m.group())&q),default=None)
    offset=(max(0,min(len(text)-WINDOW,matched.start()-100))
        if matched and terms(matched.group())&q else len(text)-WINDOW)
    return offset,text[offset:offset+WINDOW]


def execute_reads(checkpoint,history,cards,spans,actions,raw,incumbent, *, previous_reads=()):
    if not isinstance(raw,dict) or not set(raw)>={'reads'} or not isinstance(raw['reads'],list) or len(raw['reads'])>READ_LIMIT:
        raise ValueError('Expected bounded read requests')
    requests={}
    allowed={n['op'] for n in actions}
    for item in raw['reads']:
        if (not isinstance(item,dict) or set(item)!={'op','step','query'}
                or item['op'] not in allowed or item['op'] in requests or type(item['step']) is not int
                or item['step'] not in cards or not isinstance(item['query'],str) or len(item['query'])>160):
            raise ValueError('Unknown, repeated or malformed read action')
        requests[item['op']]=item
    excluded={receipt['step'] for receipt in previous_reads if receipt['status']=='read'}
    used=set(excluded)
    receipts=[]
    for i,node in enumerate(actions):
        op=node['op']
        request=requests.get(op)
        if request is None and not node['required']:
            continue
        base=request['query'] if request else incumbent.get('selected_event',{}).get('quote','')[:160]
        # Compose the separating query from the pre-declared predicates carried beside
        # `reads` (requests_for_fact threads fact.incumbent_prediction /
        # alternative_prediction). It leads the ranking/window-center so the read
        # targets the separating window while honoring the 160-char bound.
        query=_separating_query(base,raw)
        anchor=node['anchor']
        if anchor=='failure':
            pivot=len(history)-1
        elif anchor=='incumbent':
            pivot=incumbent['step']
        else:
            pivot=request['step'] if request else incumbent['step']
        step=choose_step(op,pivot,query,history,node['scope'],used,excluded=excluded)
        if step is None or step not in cards or not history[step]['content'].strip():
            receipts.append({'op':op,'pivot':pivot,'status':'no_source'})
            continue
        used.add(step)
        original=history[step]['content']
        offset,text=extract(original,query)
        handle=f'r{len(previous_reads)+i}'
        card=cards[step]
        spans[handle]=checkpoint.record_read(card['id'],step,offset,text,original)
        receipts.append({'op':op,'pivot':pivot,'status':'read','step':step,'offset':offset,
            'handle':handle,'speaker':card['recorded_speaker'],'text':text})
    return receipts

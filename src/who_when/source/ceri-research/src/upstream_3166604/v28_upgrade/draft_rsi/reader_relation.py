"""Executable source selection and relationship rules with bounded typed edits."""
from collections import Counter
import re

from v28_rsi.core import V28Checkpoint, digest


SEED = {'reader': {'near': 2, 'coverage': 2, 'mention': 2, 'failure': 1},
        'relations': {'overlap': 2, 'adjacency': 1, 'cross_actor': 1, 'backward': 2}}
READ_LIMIT = 14
LINK_LIMIT = 20


def terms(text):
    return set(re.findall(r'\b[a-zA-Z_][a-zA-Z_0-9]{2,}\b', text.casefold()))


def observed_quotes(reads):
    """The actually-observed source quotations with their exact locator IDs.

    Only reads whose status is 'read' are observed facts; every other receipt
    (no_source, etc.) is not a quotation and can never entail or contradict a
    prediction. Each returned item pairs a locator ID (rN) with its verbatim quote
    so a predicate can be BOUND to the specific observed text that entails it.
    """
    return [{'id': r.get('handle'), 'quote': r.get('text', '')}
            for r in reads if r.get('status') == 'read']


# Canonical per-side statuses the support map emits. A predicate is SUPPORTED only
# when a quoted read entails the fact it asserts; CONTRADICTED when a quoted read
# entails the NEGATION of that fact; UNKNOWN when no observed read entails either
# the fact or its negation (a bare mention of an actor or term is never an observation).
SUPPORT_STATUSES = ('supported', 'contradicted', 'unknown')


def bind_support_map(report):
    """Deterministically map a per-predicate entailment report to the canonical
    support map consumed by relation_revision.resolve.

    `report` is the structured judgment of an entailment judge (a model call routed
    through the supplied gate) and has one entry per side:

        {'incumbent': {'status': 'supported'|'contradicted'|'unknown',
                       'locators': [id, ...]},
         'alternative': {'status': ..., 'locators': [id, ...]}}

    This is the pure, offline-testable core of the support map. It performs no
    token matching of its own: it only normalizes each side's judged status to one of
    the three canonical values, records the exact observed locator ID(s) that entail
    (or contradict) the predicate, and computes the separating flag. A side left
    unobserved by the judge is UNKNOWN, not supported; a locator that names an
    unobserved source is dropped rather than invented.

    The separating flag marks a map as re-attribution-worthy. Beyond the strict
    supported/contradicted pair (the mutual_separation signal), it also recognizes the
    alternative_supported-relevant asymmetric map -- alternative supported while the
    incumbent is merely NOT supported (unknown or contradicted) -- so the weak
    alternative_supported discriminator can diverge from mutual_separation on a
    reachable support state rather than remaining an inert knob.
    """
    bounded = {'incumbent': 'unknown', 'alternative': 'unknown'}
    locators = {'incumbent': [], 'alternative': []}
    if isinstance(report, dict):
        for side in ('incumbent', 'alternative'):
            entry = report.get(side)
            if isinstance(entry, dict):
                status = entry.get('status')
                if status in SUPPORT_STATUSES:
                    bounded[side] = status
                ids = entry.get('locators') or entry.get('locator_ids') or []
                locators[side] = [h for h in ids if isinstance(h, str) and h]
    separating = (
        bounded['incumbent'] == 'supported' and bounded['alternative'] == 'contradicted'
    ) or (
        bounded['alternative'] == 'supported' and bounded['incumbent'] != 'supported'
    )
    return {'incumbent_prediction': bounded['incumbent'],
            'alternative_prediction': bounded['alternative'],
            'incumbent_locators': locators['incumbent'],
            'alternative_locators': locators['alternative'],
            'separating': separating}


ENTAILMENT_SYSTEM = (
    'You judge ENTAILMENT between two mutually-exclusive observation predicates and '
    'verbatim source quotations. A predicate is SUPPORTED by a quotation only when the '
    'quotation actually entails the fact the predicate asserts (the observable entity '
    'and its asserted value/event are present in the quote). It is CONTRADICTED when a '
    'quotation entails the NEGATION of that fact. It is UNKNOWN when no observed '
    'quotation entails either the fact or its negation; merely mentioning an actor or a '
    'term is never observing the fact. Bind each predicate to the exact locator ID(s) of '
    'the quotation(s) that entail or contradict it. Do not use gold, task IDs, or any '
    'label not present in the input. Return JSON with exactly this shape: '
    '{"incumbent":{"status":"supported|contradicted|unknown","locators":["id",...]},'
    '"alternative":{"status":"...","locators":["id",...]}}.'
)


def entailment_request(incumbent_prediction, alternative_prediction, reads,
                       search_term=None):
    """Build the structured entailment-judgment payload (no gold, no task IDs).

    `search_term` is the case's own discriminating probe (the observable phrase
    `execute_reads` used to locate each read); it is carried so a deterministic
    fallback can gate a recovered non-unknown status on that phrase actually
    appearing verbatim in an observed read, never fabricating from absence.
    """
    request = {'incumbent_prediction': incumbent_prediction,
               'alternative_prediction': alternative_prediction,
               'observed_quotes': observed_quotes(reads)}
    if search_term:
        request['search_term'] = search_term
    return request


def prediction_support(reads, incumbent_prediction, alternative_prediction,
                       judge=None, folder=None, search_term=None):
    """Map an observed read set to a per-prediction support status via semantic
    entailment, not token overlap.

    Each mutually-exclusive observation predicate (`incumbent_prediction` /
    `alternative_prediction`) is BOUND to the actual observed source quotation:
    SUPPORTED only when a quoted read entails the fact the predicate asserts,
    CONTRADICTED when a quoted read entails the negation of that fact, and UNKNOWN
    when the observable is absent from every read (mentioning an actor or term is
    never treated as observing the fact).

    The entailment judgment is performed by `judge` (a model call routed through the
    supplied gate), which receives `entailment_request(...)` and the study `folder`
    and returns the per-side report consumed by `bind_support_map`. When no judge is
    supplied (offline, or before any read is observed), the support map is the honest
    all-unknown default: no observation entails or contradicts either predicate.

    Returns the canonical support map with per-side status, the separating flag, and
    the exact observed locator ID(s) bound to each predicate.
    """
    report = None
    if judge is not None:
        report = judge(entailment_request(incumbent_prediction, alternative_prediction,
                                          reads, search_term), folder)
    return bind_support_map(report)


# Named-actor tokens use the case's own speaker vocabulary so no task/actor identity
# is ever hardcoded. A capitalized token is only treated as an actor when it matches a
# speaker the trajectory actually recorded.
def named_actors(text, speakers):
    """Actor names occurring in `text` that the case itself recorded as speakers."""
    known={s for s in speakers if s and len(s)>=2}
    return {s for s in known if re.search(r'\b'+re.escape(s.casefold())+r'\b', text.casefold())}


def query_actors(fact, incumbent_agent, speakers):
    """The non-incumbent actors the observable/alternative text explicitly implicates.

    These are exactly the actors whose own behavior must be evidenced to resolve the
    dispute. They are derived from the case's recorded speaker vocabulary, never from a
    hardcoded name.
    """
    text=' '.join(fact.get(k,'') for k in ('observable','alternative_explanation','alternative_prediction'))
    return named_actors(text, speakers)-{incumbent_agent}


def bears_on_observable(fact, incumbent_agent, reads, speakers):
    """Return the set of engaged queried actors the read set actually reaches.

    When the observable questions a non-incumbent actor's behavior (execution of a tool
    action, a failed retrieval, etc.), reads that only restate the incumbent's own
    instruction cannot resolve it: at least one read must engage that queried actor.
    Returns the engaged queried actors (possibly empty). Callers that need the
    bearing predicate distinguish `queried` (from query_actors) being empty versus
    an empty engaged set when `queried` is non-empty.
    """
    queried=query_actors(fact, incumbent_agent, speakers)
    read_speakers={r.get('speaker') for r in reads if r.get('status')=='read'}
    read_text=' '.join(r.get('text','') for r in reads if r.get('status')=='read')
    engaged={a for a in queried if a in read_speakers
             or re.search(r'\b'+re.escape(a.casefold())+r'\b', read_text.casefold())}
    if not queried:
        # The observable implicates no recorded actor name (role-referenced actor a
        # literal match misses): fall back to deriving the engaged actor from the read
        # content itself.
        return _read_derived_engaged(fact, incumbent_agent, reads)
    return engaged


def _read_derived_engaged(fact, incumbent_agent, reads):
    """Read-derivation fallback for when the observable text implicates no recorded
    actor name (query_actors returns empty): a non-incumbent actor is engaged when it
    is the speaker of an observed read whose quote carries the dispute search_term or
    an alternative-prediction distinguishing token.

    Two tiers, strongest signal first. (1) A read whose quote carries the search_term
    verbatim engages its speaker; this is the distinctive content the dispute centres
    on (a provenance phrase, a raised error, a warning). (2) Only when no read carries
    the search_term, a read carrying any token that distinguishes the alternative_prediction
    from the incumbent_prediction (the alternative half of the symmetric difference)
    engages its speaker. Actors are drawn only from recorded speakers of observed reads
    (never invented), and the incumbent is never engaged.
    """
    observed=[r for r in reads if r.get('status')=='read' and r.get('speaker') != incumbent_agent]
    search_term=(fact.get('search_term') or '').casefold()
    if search_term:
        engaged={r.get('speaker') for r in observed
                 if search_term in (r.get('text') or '').casefold()}
        if engaged:
            return {a for a in engaged if a}
    inc=fact.get('incumbent_prediction') or ''
    alt=fact.get('alternative_prediction') or ''
    if not inc or not alt:
        return set()
    alt_dist=set(terms(inc)) ^ set(terms(alt))
    alt_dist &= set(terms(alt))
    if not alt_dist:
        return set()
    return {r.get('speaker') for r in observed
            if alt_dist & set(terms(r.get('text') or ''))}


def source_handle_contract(spans,reads=()):
    """Expose exact observed locator IDs; never infer one from prose/step labels."""
    observed=[r['handle'] for r in reads if r.get('status')=='read']
    original=sorted(h for h in spans if h not in observed)
    return {'original_excerpt_ids':original,'observed_read_ids':observed,
        'numeric_step_fields':['alternative_step','dispute.pivot'],
        'citation_id_fields':['event_span','commitment_span','witness_span'],
        'rule':'Use an exact listed excerpt/read ID. A numeric step is not a citation ID. Never emit Step N plus prose or invent an ID.',
        'original_example':original[0] if original else None,
        'read_example':observed[0] if observed else None}


def patch(parent, proposal):
    if not isinstance(proposal,dict) or set(proposal)!={'base_hash','changes'} or proposal['base_hash']!=digest(parent):
        raise ValueError('Edit must name the exact executable ancestor')
    edits=proposal['changes']
    if not isinstance(edits,dict) or not 1<=len(edits)<=2:
        raise ValueError('Edit one or both roles')
    child={role:dict(values) for role,values in parent.items()}
    changes=0
    for role,values in edits.items():
        if (role not in child or not isinstance(values,dict) or not values
                or not set(values)<=set(child[role])
                or any(type(v) is not int or not 0<=v<=5 for v in values.values())):
            raise ValueError('Unregistered operator or weight outside 0..5')
        changes+=len(values)
        child[role].update(values)
    if changes>4 or child==parent:
        raise ValueError('Require an executable change affecting at most four weights')
    return child


def source_packet(case,request,public,incumbent,skill):
    checkpoint=V28Checkpoint(case,request)
    history=public['history']
    checkpoint.register_history(history)
    view=checkpoint.evolution_view()
    cards={}
    for c in view['event_cards']+view.get('available_original_events',[]):
        existing=cards.get(c['step'])
        if existing is None or (existing['agent']!=existing['recorded_speaker']
                and c['agent']==c['recorded_speaker']):
            cards[c['step']]=c
    word_sets=[terms(h['content']) for h in history]
    frequency=Counter(word for ws in word_sets for word in ws)
    target=incumbent['step']
    failure=word_sets[-1] if history else set()
    focus=terms(incumbent.get('reason',''))|terms(incumbent.get('selected_event',{}).get('quote',''))
    def similarity(a,b):
        return sum(1/frequency[word] for word in a&b if frequency[word])/(1+len(a&b)**0.5)
    selected=[]
    if target in cards:
        selected.append(target)
    reader=skill['reader']
    while len(selected)<min(READ_LIMIT,len(cards)):
        def rank(step):
            separation=min((abs(step-i) for i in selected),default=1)
            ws=word_sets[step]
            return (reader['near']/(1+abs(step-target))
                +reader['coverage']*separation/max(1,len(cards))
                +reader['mention']*similarity(ws,focus)
                +reader['failure']*similarity(ws,failure),-step)
        selected.append(max((i for i in cards if i not in selected),key=rank))
    spans={}
    events=[]
    for step in sorted(selected):
        card=cards[step]
        excerpts=[]
        windows=card['source_windows']
        for prefix,window in zip(('a','b'),(windows[0],windows[-1]),strict=True):
            text=window['content']
            pos=0 if prefix=='a' else max(0,len(text)-550)
            content=text[pos:pos+550]
            key=f'{step}{prefix}'
            if content.strip():
                spans[key]={'card_id':card['id'],'quote':content}
                excerpts.append({'id':key,'text':content})
        events.append({'step':step,'speaker':card['recorded_speaker'],'excerpts':excerpts})
    rel=skill['relations']
    links=[]
    for a in selected:
        for b in selected:
            if a>=b:
                continue
            overlap=word_sets[a]&word_sets[b]
            cues=sorted(overlap,key=lambda w:(frequency[w],w))[:4]
            value=(rel['overlap']*similarity(word_sets[a],word_sets[b])+rel['adjacency']/(b-a)
                +rel['cross_actor']*int(cards[a]['recorded_speaker']!=cards[b]['recorded_speaker'])
                +rel['backward']*similarity(word_sets[b],failure))
            links.append((value,a,b,cues))
    links.sort(key=lambda x:(-x[0],x[1],x[2]))
    packet={'task':view['task'],'reference_task_answer':view.get('reference_task_answer'),
        'incumbent':{k:incumbent[k] for k in ('agent','step','reason')},
        'original_events':events,
        'links_to_test':[{'from':a,'to':b,'shared_terms':cues} for _,a,b,cues in links[:LINK_LIMIT]]}
    packet['source_handle_contract']=source_handle_contract(spans)
    return checkpoint,packet,spans


def append_proposals(checkpoint,spans,raw,skill):
    if not isinstance(raw,dict) or set(raw)!={'hypotheses'} or not isinstance(raw['hypotheses'],list) or len(raw['hypotheses'])>2:
        return ['Malformed hypothesis list']
    failures=[]
    for h in raw['hypotheses']:
        try:
            if set(h)!={'event_span','witness_span','action','effect','boundary'}:
                raise ValueError('Malformed hypothesis')
            own,witness=spans[h['event_span']],spans[h['witness_span']]
            if h['event_span']==h['witness_span'] or own==witness:
                raise ValueError('Need distinct commitment and consequence witnesses')
            citations=[own,witness]
            checkpoint.append_explanation({'card_id':own['card_id'],'action':h['action'],
                'failure_influence':h['effect'],'responsibility_boundary':h['boundary'],
                'premises':[{'conclusion':h['effect'],'warrant':h['boundary'],'status':'unknown','citations':citations}]},
                operator_hash=digest(skill),parent_u_hash=digest(SEED))
        except (KeyError,TypeError,ValueError) as exc:
            failures.append(str(exc)[:240])
    return failures

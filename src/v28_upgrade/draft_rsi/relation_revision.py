"""Handle-safe relation hypotheses that may be revised after original reads."""
import copy
import re

from draft_rsi.disputed_fact import migrate, revise, validate_dispute
from draft_rsi.reader_relation import bears_on_observable, query_actors, prediction_support
from draft_rsi.source_actions import INITIAL
from v28_rsi.core import digest

SEED={'focus':'balanced','revision':'if_contradicted','discriminator':'mutual_separation'}
FOCUS={
    'balanced':'Distinguish authorship, relay, tool preconditions and independent effects.',
    'authorship':'Trace who first commits to the disputed value and distinguish repetition or recovery.',
    'precondition':'Trace the exact tool arguments, inputs and observed result before assigning responsibility.',
    'independent':'Compare the concrete downstream effect of separately introduced errors.',
}
REVISION={
    'if_contradicted':'Revise the alternative if the new witness contradicts one of its premises and supports a concrete replacement.',
    'if_incomplete':'Revise if the new witness contradicts the alternative or resolves an essential missing premise with a concrete replacement.',
}
# The prediction-discriminator: the separating predicate that maps the entailment support map to a
# re-attribution. Previously this was a hardcoded inline boolean in resolve(); exposing it as a
# learnable relation field is the successor's second half (the prediction-discriminator as learnable).
DISCRIMINATOR={
    'mutual_separation':'Re-attribute only when one prediction is SUPPORTED and the other CONTRADICTED.',
    'alternative_supported':'Re-attribute when the alternative is SUPPORTED (incumbent merely not supported).',
}


def discriminator_decides(discriminator, support):
    """Map a support map to (prefers_alternative, prefers_incumbent) under a learnable discriminator.

    mutual_separation (default, prior-hardcoded behavior): re-attribute only on the strongest
    separating signal (one side SUPPORTED and the other CONTRADICTED).
    alternative_supported: a weaker gate that re-attributes whenever the alternative is SUPPORTED
    (even if the incumbent is merely unknown rather than contradicted). This is a genuine,
    falsifiable knob: it widens re-attribution without turning a bare mention into evidence.
    """
    if not isinstance(support, dict):
        return False, False
    if discriminator == 'alternative_supported':
        return (support.get('alternative_prediction') == 'supported',
                (support.get('incumbent_prediction') == 'supported'
                 and support.get('alternative_prediction') != 'supported'))
    # default mutual_separation
    return ((support.get('alternative_prediction') == 'supported'
             and support.get('incumbent_prediction') == 'contradicted'),
            (support.get('incumbent_prediction') == 'supported'
             and support.get('alternative_prediction') == 'contradicted'))


def edit_skill(parent,raw):
    if not isinstance(raw,dict) or set(raw)!={'base_hash','relation','reader'} or raw['base_hash']!=digest(parent):
        raise ValueError('Name the exact combined executable ancestor')
    child=copy.deepcopy(parent)
    changes=raw['relation']
    if not isinstance(changes,dict) or not set(changes)<=set(SEED):
        raise ValueError('Unknown relation edit')
    for k,v in changes.items():
        if v not in (FOCUS if k=='focus' else REVISION if k=='revision' else DISCRIMINATOR):
            raise ValueError('Unknown relation operator')
    reader_change=False
    if raw['reader'] is not None:
        reader=raw['reader']
        if (not isinstance(reader,dict) or set(reader)!={'kind','actions'}
                or reader['kind'] not in parent['reader']):
            raise ValueError('Invalid Reader edit')
        if reader['actions']!=parent['reader'][reader['kind']]:
            child['reader']=revise(parent['reader'],dict(reader,base_hash=digest(parent['reader'])))
            reader_change=True
    # The f1d94b bundle must be rejected: the alternative_supported discriminator is a
    # standalone widening knob and may NOT be bundled with an unrelated simultaneous
    # reader-action change or a revision-trigger change. The pure discriminator-only edit
    # and a pure reader-only edit both remain legal.
    if (changes.get('discriminator')=='alternative_supported'
            and (('revision' in changes and changes['revision']!=parent['relation'].get('revision'))
                 or reader_change)):
        raise ValueError('Cannot bundle alternative_supported discriminator with a revision or reader change')
    child['relation'].update(changes)
    if child==parent:
        raise ValueError('Require at least one executable change')
    return child


def get_dispute(raw,cards):
    if not isinstance(raw,dict) or set(raw)!={'dispute','alternative_step'}:
        raise ValueError('Expected dispute plus an optional provisional alternative step')
    fact=validate_dispute({'dispute':raw['dispute']},cards)
    step=raw['alternative_step']
    if step is not None and (type(step) is not int or step not in cards or fact is None):
        raise ValueError('Provisional alternative step is outside original source')
    return fact,step


def source_handle(value,allowed):
    if not isinstance(value,str):
        raise ValueError('Expected a source handle')
    if value in allowed:
        return value
    # Only use the unambiguous locator before any free-text citation.
    prefix=re.split(r'[:：\n]',value,maxsplit=1)[0]
    matches=set(re.findall(r'(?<!\w)(?:r[0-2]|\d+[ab])(?!\w)',prefix))&set(allowed)
    if len(matches)!=1:
        raise ValueError('Decorated source handle is ambiguous or unavailable')
    return next(iter(matches))


def initial_active_policy():
    """The identical starting active policy for BOTH fixed and evolving arms.

    The contract requires every candidate arm to start from the same seed so that a
    later difference in later-use receipts / activated successors can be attributed
    to evolution, not to a different initial memory. The seed is the same relation
    focus/revision/discriminator and the same three kind-agnostic reader actions the
    previous frozen arm already used.
    """
    return {'relation': {'focus': 'balanced', 'revision': 'if_contradicted',
                         'discriminator': 'mutual_separation'},
            'reader': migrate(INITIAL)}


def usefulness_supported(receipts):
    """Gold-free usefulness gate over observed run_case receipts.

    A receipt is a measured effectiveness signal only when the frozen comparison
    actually CHANGED THE DECISION AWAY FROM THE INCUMBENT on observed, entailment-
    backed content: a separating prediction_support map was bound into a scored
    re-attribution (scored_reattribution is True). This is the process outcome the
    agent/step/joint metric reads, and is ALREADY logged in the run_case result.

    This reads ONLY the scored_reattribution process outcome and never gold:
    mistake_agent / mistake_step are FORBIDDEN_GOLD in v28_rsi.core and are not
    consulted. A bare separating support map, an appended/after re-attribution, or
    mere structural validity are NOT usefulness without a scored re-attribution.
    Returns the count of useful receipts (the caller gates on a non-zero count over
    the last 8).
    """
    count = 0
    for r in receipts or ():
        if not isinstance(r, dict):
            continue
        if r.get('scored_reattribution') is True:
            count += 1
    return count


def propose_successor(active_policy, raw):
    """Structurally validate a learner-proposed skill edit against the current policy.

    A proposal must name the exact executable ancestor (base_hash = digest(active_policy))
    and change at least one registered relation/reader operator; edit_skill enforces both.
    Returns the validated successor policy, or raises ValueError with the rejection reason.
    This is the deterministic, offline-safe validation gate that both arms share; the
    difference is ONLY whether a valid successor is activated (evolving) vs logged (fixed).
    """
    try:
        return edit_skill(active_policy, raw)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


class TrialController:
    """Cross-task trial state for the fixed/evolving comparison.

    Holds the active policy (the full skill dict bound into every role-request payload),
    its digest (active_hash), the ordered ancestry of every proposal -> validation ->
    activation decision, inherited failed drafts, and later-use receipts. In 'fixed' mode
    proposals are logged but the active policy/hash are immutable; in 'evolving' mode a
    structurally validated successor becomes the new active policy and its hash is bound
    into subsequent role requests, producing a later-use receipt.
    """

    VALID_MODES = ('fixed', 'evolving')

    def __init__(self, mode, initial_state=None):
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got {mode!r}")
        if initial_state is None:
            initial_state = initial_active_policy()
        # The host passes the frozen seed under the 'skill' key
        # ({'skill': seed, 'experience': [], 'active_rules': [], 'drafts': []});
        # a bare invocation may pass the policy directly or under 'active_policy'.
        if isinstance(initial_state, dict) and 'skill' in initial_state:
            policy = copy.deepcopy(initial_state['skill'])
        elif isinstance(initial_state, dict) and 'active_policy' in initial_state:
            policy = copy.deepcopy(initial_state['active_policy'])
        else:
            policy = copy.deepcopy(initial_state)
        if not isinstance(policy, dict) or 'reader' not in policy or 'relation' not in policy:
            raise ValueError('initial_state must carry a relation/reader active policy')
        self.mode = mode
        self.active_policy = policy
        self.active_hash = digest(policy)
        # Ordered ancestry: each entry records proposal -> validation -> activation.
        self.drafts = []
        # Inherited failed drafts carried verbatim into the next round's learner context.
        self.inherited_drafts = copy.deepcopy(initial_state.get('drafts', []) or [])
        # Later-use receipts: a hash is 'used' when it is bound into a role request.
        self.use_receipts = []
        self.updates = 0
        self.task_receipts = []

    def _bind(self, payload):
        """Force the active policy and its digest into a role-request user payload so the
        host can audit that solving/learning actually used the current policy."""
        bound = copy.deepcopy(payload)
        bound['active_policy'] = copy.deepcopy(self.active_policy)
        bound['active_skill_hash'] = self.active_hash
        return bound

    def record_use(self, request_payload):
        """Record that a role request actually carried the active policy/hash."""
        self.use_receipts.append({'active_skill_hash': self.active_hash,
                                  'bound_hash': request_payload.get('active_skill_hash'),
                                  'used_policy': bool(
                                      request_payload.get('active_skill_hash') == self.active_hash
                                      and request_payload.get('active_policy') == self.active_policy)})

    def propose(self, raw, useful=True):
        """Validate a learner proposal; returns (successor_or_None, validation).

        validation is 'valid' or 'rejected' (the rejection reason is stored on the
        ancestry entry, not returned). In evolving mode a valid successor is activated
        (updating active_policy/hash and recording the proposal->validation->activation
        ancestry) ONLY when it is usefulness-backed (useful=True): a gold-free measured
        effectiveness signal from the frozen comparison supports it. A structurally-valid
        successor with no usefulness signal (useful=False) is logged-but-not-activated
        (validation stays 'valid', activated stays False, activation_blocked='usefulness'),
        preserving the proposal -> validation -> activation ancestry and inherited-drafts
        contract. In fixed mode the proposal is ONLY logged; active_policy/hash never change.
        """
        try:
            successor = propose_successor(self.active_policy, raw)
            validation = 'valid'
            reason = None
        except ValueError as exc:
            successor = None
            validation = 'rejected'
            reason = str(exc)
        entry = {'base_hash': self.active_hash,
                 'proposal': copy.deepcopy(raw),
                 'validation': validation,
                 'validation_error': reason,
                 'successor_hash': digest(successor) if successor is not None else None,
                 'activated': False}
        if successor is not None and self.mode == 'evolving':
            if useful:
                self.active_policy = successor
                self.active_hash = digest(successor)
                self.updates += 1
                entry['activated'] = True
                entry['activated_hash'] = self.active_hash
            else:
                entry['activation_blocked'] = 'usefulness'
        self.drafts.append(entry)
        self.inherited_drafts.append(copy.deepcopy(entry))
        return successor, validation

    def export(self):
        """trial_state(): the JSON-exposed contract for the host comparer.

        Exposes active_policy plus active_hash = digest(active_policy); the host
        asserts active_hash == digest(active_policy) and that fixed/evolving start
        identical. (The role-request payload separately carries active_skill_hash,
        which is the same digest but named for the request contract.)
        """
        return {'mode': self.mode,
                'active_policy': copy.deepcopy(self.active_policy),
                'active_hash': self.active_hash,
                'updates_activated': self.updates,
                'observed_task_count': len(self.task_receipts),
                'validation_scope': 'structural validity gated by a gold-free usefulness signal from the frozen comparison',
                'inherited_drafts': copy.deepcopy(self.inherited_drafts),
                'drafts': copy.deepcopy(self.drafts),
                'later_use_receipts': copy.deepcopy(self.use_receipts)}


def _competing_card(engaged, reads, spans, incumbent_card_id, witness=None):
    """Map an engaged queried actor to a handle whose card differs from the
    incumbent's. When the witness observation itself is spoken by a non-incumbent
    engaged actor, that actor is the responsible party: promote its card via a
    DISTINCT span (an original excerpt) -- continuing past the witness-equal candidate
    rather than returning the disputed observation -- so the promoted handle names a
    genuinely different source window of the same engaged card. Otherwise fall back to
    the first observed read from an engaged actor whose card differs.

    Returns None when no read from an engaged actor carries a distinct card."""
    observed=[r for r in reads if r.get('status')=='read']
    if (witness is not None and witness in spans
            and spans[witness].get('card_id')!=incumbent_card_id):
        wcard=spans[witness]['card_id']
        wspeaker=next((r.get('speaker') for r in observed if r.get('handle')==witness), None)
        if wspeaker in engaged:
            for handle, span in spans.items():
                if span.get('card_id')==wcard and span != spans[witness]:
                    return handle
    for actor in engaged:
        for r in observed:
            if r.get('speaker')!=actor or r.get('handle') not in spans:
                continue
            if spans[r['handle']].get('card_id')==incumbent_card_id:
                continue
            if witness is not None and spans[r['handle']]==spans.get(witness):
                continue
            return r['handle']
    return None


def scored_reattribution(checkpoint, spans, cards, handle, reason):
    """Build a validate_decision-compatible SCORED decision for the card identified by
    `handle` (an observed read ID or original excerpt ID).

    This is the successor's first half: bind the support-map re-attribution into the
    scored decision field (the one the arm's agent/step/joint metric is computed from)
    instead of merely appending an explanation. The returned dict satisfies the frozen
    v28 validate_decision() schema (selected_card id is an event_card, step == card's
    step, selected_event carries a verbatim source quote, agent is a recorded agent), so
    the re-attribution is still validated by v28 — it just sets the scored value
    deterministically from the entailment support map instead of only via the v28 model
    pick. Returns None when the handle does not resolve to a distinct, quotable card.
    """
    try:
        cite = spans[handle]
        step = checkpoint.citation_step(cite)
    except (KeyError, TypeError, ValueError):
        return None
    card = cards.get(step) if isinstance(step, int) else None
    if card is None or card.get('id') != cite.get('card_id'):
        return None
    agent = card.get('recorded_speaker') or card.get('agent')
    quote = cite.get('quote', '')
    if not isinstance(agent, str) or not isinstance(quote, str) or not quote:
        return None
    decision = {'agent': agent, 'step': step,
                'selected_candidate_id': card['id'],
                'selected_event': {'source_step': step, 'quote': quote},
                'reason': str(reason) if reason else 'support-map re-attribution'}
    try:
        # Validate through the frozen v28 schema (no model call); only ON-write if valid.
        return checkpoint.validate_decision(decision, require_quote=True)
    except ValueError:
        return None


def resolve(raw,reads,spans,revision_mode,fact=None,incumbent_agent=None,speakers=None,
        incumbent_step=None,incumbent_card_id=None,judge=None,folder=None,
        discriminator='mutual_separation'):
    if not isinstance(raw,dict) or raw.get('verdict') not in ('incumbent','alternative','revised','inconclusive'):
        raise ValueError('Invalid evidence verdict')
    verdict=raw['verdict']
    if verdict=='inconclusive':
        return verdict,None
    observed={r['handle'] for r in reads if r['status']=='read'}
    witness=source_handle(raw.get('witness_span'),observed)
    # Prediction->observation support map. Competing observation predicates are bound
    # to the actual observed source quotation by semantic ENTAILMENT (judged through
    # the supplied gate), never by token overlap or actor-name mention. A predicate is
    # SUPPORTED only when a quoted read entails the fact it asserts, CONTRADICTED when
    # a quote entails its negation, UNKNOWN when the observable is absent from every
    # read. The verdict is a CLAIM; only a located, entailing read is an observed fact.
    support = None
    if fact is not None and isinstance(fact, dict) and \
       fact.get('incumbent_prediction') and fact.get('alternative_prediction'):
        support = prediction_support(reads, fact['incumbent_prediction'],
                                     fact['alternative_prediction'],
                                     judge=judge, folder=folder,
                                     search_term=fact.get('search_term'))
    vocab=set(speakers) if speakers else {r.get('speaker') for r in reads if r.get('status')=='read'}
    if incumbent_agent:
        vocab.add(incumbent_agent)
    engaged=bears_on_observable(fact, incumbent_agent, reads, vocab) if fact is not None else set()
    # Evidence preference from observed entailment (never actor-name engagement or token
    # overlap). The model verdict is a CLAIM; the entailment support map decides which
    # side the actual read content entails. The separating predicate is the LEARNABLE
    # discriminator (not a hardcoded inline boolean): it maps the support map to a
    # re-attribution preference. Absent/unobserved content yields no preference and defers
    # to the structural distinctness checks below.
    prefers_alternative, prefers_incumbent = discriminator_decides(discriminator, support)
    if verdict == 'incumbent':
        # Content backs the alternative: the incumbent verdict is a claim contradicted by
        # evidence. Re-attribute to the engaged non-incumbent actor's distinct card when
        # one exists; otherwise the claim cannot be committed and is downgraded.
        if prefers_alternative:
            if incumbent_card_id is not None:
                promoted = _competing_card(engaged, reads, spans, incumbent_card_id, witness)
                if promoted is not None and spans[promoted] != spans[witness]:
                    actor = next((r['speaker'] for r in reads
                                  if r.get('handle') == promoted and r.get('status') == 'read'), '')
                    boundary = (f"{actor} is responsible for {fact['alternative_prediction']}"
                                if actor else fact['alternative_explanation'])
                    return 'alternative', {'event_span': promoted, 'witness_span': witness,
                        'action': fact['alternative_explanation'],
                        'effect': fact['alternative_prediction'], 'boundary': boundary,
                        'support': support}
                # Witness-card fallback: when the separating content backs the alternative
                # but _competing_card() found no distinct second card (no engaged competing
                # actor, or the only competing card equals the witness), the witness_span's
                # OWN card may still name a non-incumbent recorded speaker. Promote a
                # DISTINCT span of that same witness card (an original excerpt, resolved via
                # spans[witness]['card_id']), so the re-attribution fires on the witness's
                # own card rather than degrading to inconclusive. A distinct span (not the
                # read handle itself) keeps append_proposals' distinct event/commitment
                # requirement satisfied while still naming the witness's card.
                if witness is not None and witness in spans:
                    wcard = spans[witness].get('card_id')
                    wspeaker = next((r.get('speaker') for r in reads
                                     if r.get('handle') == witness and r.get('status') == 'read'), None)
                    if (wcard is not None and wcard != incumbent_card_id
                            and isinstance(wspeaker, str) and wspeaker
                            and wspeaker != incumbent_agent):
                        own = None
                        for handle, span in spans.items():
                            if (handle != witness and span.get('card_id') == wcard
                                    and span != spans[witness]):
                                own = handle
                                break
                        if own is not None:
                            boundary = (f"{wspeaker} is responsible for {fact['alternative_prediction']}"
                                        if wspeaker else fact['alternative_explanation'])
                            return 'alternative', {'event_span': own, 'witness_span': witness,
                                'action': fact['alternative_explanation'],
                                'effect': fact['alternative_prediction'], 'boundary': boundary,
                                'support': support}
            return 'inconclusive', None
        # Content silent or backs the incumbent: retain the incumbent (a mention of a
        # non-incumbent actor without distinctive content is not evidence against it).
        return verdict, None
    own=source_handle(raw.get('commitment_span'),spans)
    if spans[witness]==spans[own]:
        raise ValueError('Need distinct evidence for commitment and disputed observation')
    # A committed alternative that merely re-affirms the incumbent's own card is not a
    # distinct alternative. But when the read set actually engages a queried non-incumbent
    # actor whose card differs from the incumbent's, promote that engaged actor's competing
    # card into the alternative instead of dropping to inconclusive.
    if incumbent_card_id is not None and spans[own].get('card_id')==incumbent_card_id:
        promoted=_competing_card(engaged, reads, spans, incumbent_card_id, witness)
        if promoted is None or spans[promoted]==spans[witness]:
            return 'inconclusive',None
        own=promoted
    # Content backs the incumbent: the alternative/revised claim is contradicted by the
    # observed read content, so it must not be committed.
    if prefers_incumbent:
        return 'inconclusive', None
    if verdict=='revised':
        trigger=raw.get('revision_trigger')
        if trigger!='contradicted' and not (trigger=='completed' and revision_mode=='if_incomplete'):
            raise ValueError('Revision does not match the executable relation skill')
        revised=raw.get('new_explanation')
        if not isinstance(revised,str) or not 1<=len(revised.strip())<=1200:
            raise ValueError('Revised alternative must state the corrected premise')
    for key in ('action','effect','boundary'):
        if not isinstance(raw.get(key),str) or not 1<=len(raw[key].strip())<=1200:
            raise ValueError('Incomplete causal explanation')
    return verdict,{'event_span':own,'witness_span':witness,'action':raw['action'],
        'effect':raw['effect'],'boundary':raw['boundary'],'support':support}

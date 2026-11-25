"""Executable trace probes and paired, prospective validation of their edits."""

import copy

from draft_rsi.disputed_fact import requests_for_fact
from draft_rsi.reader_relation import ENTAILMENT_SYSTEM, entailment_request, terms
from draft_rsi.relation_revision import TrialController
from draft_rsi.source_actions import edit, execute_reads
from v28_rsi.core import digest


LEARN_PROBE = """Propose one trace lookup change for an observed dispute kind.
Use failed or uninformative lookups and inherited draft feedback. The action
will be tested against its parent on later disputes of the same kind. Return JSON
{"base_hash":"exact active hash","kind":"origin|precondition|independent",
"action":{"op":"failure_backtrace|tool_precondition|read_original",
"anchor":"requested|failure|incumbent","scope":"local|full","required":true}}.
Use null for both kind and action if there is no grounded edit. Never encode a task identity or answer."""

LEARN_SCHEDULE = LEARN_PROBE + """
Add a slot field with value first or followup. Use actual dispatch and evidence receipts
to decide which slot to change. Followup runs only if the first read did not surface
the distinctive terms of a prediction. Never use a read status as a causal verdict."""


class ProbeTrial(TrialController):
    """Hold one candidate pending until it has faced the parent on later cases."""

    def __init__(self, mode, initial_state):
        super().__init__(mode, initial_state)
        self.expose_evidence = initial_state['probe_evidence']
        if type(self.expose_evidence) is not bool:
            raise ValueError('probe_evidence must be a boolean')
        # Compile the first existing executable Reader instruction for each kind.
        self.active_policy['probes'] = {
            kind: self.canonical_action(actions[0]) for kind, actions in self.active_policy['reader'].items()
        }
        self.schedule_reads = initial_state.get('schedule_reads', False)
        if type(self.schedule_reads) is not bool:
            raise ValueError('schedule_reads must be a boolean')
        if self.schedule_reads:
            self.active_policy['followup_probes'] = {
                kind: self.canonical_action(actions[1]) if len(actions) > 1 else None
                for kind, actions in self.active_policy['reader'].items()
            }
        self.active_hash = digest(self.active_policy)
        self.pending = None

    @staticmethod
    def canonical_action(action):
        node = dict(action, required=True)
        if node['op'] == 'read_original':
            node['scope'] = 'full'  # Direct reads have no search window.
        return node

    def propose_probe(self, raw, receipts):
        self.finish_pending()
        entry = {'base_hash': self.active_hash, 'proposal': copy.deepcopy(raw),
                 'validation': 'rejected', 'activated': False, 'pairs': []}
        try:
            if raw is None:
                raise ValueError('Learner proposed no edit')
            fields = {'base_hash', 'kind', 'action'}
            if self.schedule_reads:
                fields.add('slot')
            if not isinstance(raw, dict) or set(raw) != fields or raw['base_hash'] != self.active_hash:
                raise ValueError('Probe edit must identify the current parent')
            kind = raw['kind']
            if kind is None and raw['action'] is None:
                raise ValueError('Learner proposed no edit')
            observed_kinds = {r['dispute']['kind'] for r in receipts if r.get('dispute')}
            if kind not in observed_kinds or kind not in self.active_policy['probes']:
                raise ValueError('Probe kind was not observed in the preceding block')
            slot = raw.get('slot', 'first')
            if slot not in ('first', 'followup'):
                raise ValueError('Unknown plan slot')
            field = 'probes' if slot == 'first' else 'followup_probes'
            old_action = self.active_policy[field][kind]
            parent = [old_action] if old_action else []
            candidate, = edit(parent, {'base_hash': digest(parent), 'actions': [raw['action']]})
            child = self.canonical_action(candidate)
            if child == old_action:
                raise ValueError('Probe edit does not change executable behavior')
            if self.schedule_reads:
                other = 'followup_probes' if slot == 'first' else 'probes'
                if child == self.active_policy[other][kind]:
                    raise ValueError('Both plan slots would execute the same skill')
                entry['slot'] = slot
            entry.update(validation='pending', kind=kind, parent=old_action, child=child)
            self.pending = entry
        except (ValueError, TypeError) as exc:
            entry['reason'] = str(exc)
            self.inherited_drafts.append(copy.deepcopy(entry))
        self.drafts.append(entry)
        return entry

    def shadow_action(self, fact):
        if self.pending and self.pending['kind'] == fact['kind']:
            return self.pending['child']
        return None

    def plan(self, fact, *, shadow=False):
        kind = fact['kind']
        plan = {'first': self.active_policy['probes'][kind],
                'followup': self.active_policy['followup_probes'][kind]}
        if shadow:
            child = self.shadow_action(fact)
            if child is None:
                return None
            plan[self.pending['slot']] = child
        return plan

    def record_pair(self, receipt):
        if self.pending is None:
            return
        self.pending['pairs'].append(copy.deepcopy(receipt))
        if len(self.pending['pairs']) >= 4:
            self.finish_pending()

    def finish_pending(self):
        entry = self.pending
        if entry is None:
            return
        wins = sum(p['child_separates'] and not p['parent_separates'] for p in entry['pairs'])
        losses = sum(p['parent_separates'] and not p['child_separates'] for p in entry['pairs'])
        # This is a procedural proxy. Its impact on correctness is scored externally.
        passes = wins >= 2 and losses == 0 and not any(p.get('error') for p in entry['pairs'])
        entry.update(wins=wins, losses=losses, validation='passed' if passes else 'rejected',
                     reason='paired evidence separation' if passes else 'insufficient paired improvement or regression')
        if passes and self.mode == 'evolving':
            self.active_policy = copy.deepcopy(self.active_policy)
            field = 'followup_probes' if entry.get('slot') == 'followup' else 'probes'
            self.active_policy[field][entry['kind']] = copy.deepcopy(entry['child'])
            self.active_hash = digest(self.active_policy)
            self.updates += 1
            entry.update(activated=True, activated_hash=self.active_hash)
        self.inherited_drafts.append(copy.deepcopy(entry))
        self.pending = None

    def export(self):
        state = dict(super().export(), probe_evidence=self.expose_evidence,
                    validation_scope='prospective paired trace probe on the same dispute; strict separation proxy',
                    pending_probe=copy.deepcopy(self.pending))
        if self.schedule_reads:
            state['schedule_reads'] = True
            state['dispatch_experience'] = copy.deepcopy([
                receipt['dispatch'] for receipt in self.task_receipts if receipt.get('dispatch')
            ])
        return state


def strict_separation(report):
    sides = [report.get(side, {}) for side in ('incumbent', 'alternative')]
    return all(side.get('locators') for side in sides) and {side.get('status') for side in sides} == {'supported', 'contradicted'}


def lookup(checkpoint, history, cards, spans, action, fact, incumbent, *, previous_reads=()):
    request = requests_for_fact(fact, [action])
    if previous_reads:
        for key in ('incumbent_prediction', 'alternative_prediction'):
            request[key] = fact[key]
    return execute_reads(checkpoint, history, cards, spans, [action], request,
                         incumbent, previous_reads=previous_reads)


def schedule(plan, fact, perform, *, use_followup=False):
    """Spend a second read slot only when the first does not surface a predicted fact."""
    reads = perform(plan['first'], ())
    incumbent = terms(fact['incumbent_prediction'])
    alternative = terms(fact['alternative_prediction'])
    distinctive = [incumbent - alternative, alternative - incumbent]
    quotes = [row['text'] for row in reads if row['status'] == 'read']
    first_terms = set().union(*(terms(quote) for quote in quotes))
    first_status = ('no_source' if not quotes else
                    'prediction_terms_found' if any(side and side <= first_terms for side in distinctive)
                    else 'prediction_terms_missing')
    followup = plan['followup'] if use_followup or first_status != 'prediction_terms_found' else None
    steps = [{'slot': 'first', 'skill': plan['first'], 'feedback': first_status}]
    if followup is not None:
        next_reads = perform(followup, reads)
        reads = reads + next_reads
        steps.append({'slot': 'followup', 'skill': followup,
                      'feedback': next_reads[0]['status']})
    return reads, {'steps': steps, 'read_budget': 2, 'attempted_reads': len(steps)}


def paired_request(fact, parent_reads, child_reads):
    """Blind the two probes and keep each result scoped to its own citations."""
    left = entailment_request(fact['incumbent_prediction'], fact['alternative_prediction'], parent_reads)
    right = entailment_request(fact['incumbent_prediction'], fact['alternative_prediction'], child_reads)
    labels = ('a', 'b') if digest(left['observed_quotes']) <= digest(right['observed_quotes']) else ('b', 'a')
    payload = {key: left[key] for key in ('incumbent_prediction', 'alternative_prediction')}
    payload['quote_groups'] = {
        label: [dict(quote, id=label+'_'+quote['id']) for quote in quotes]
        for label, quotes in sorted(zip(labels, (left['observed_quotes'], right['observed_quotes'])))
    }
    return payload, labels


PAIRED_ENTAILMENT = (
    ENTAILMENT_SYSTEM.replace('Return JSON with exactly this shape:', 'Each quote group uses this shape:')
    + '\nJudge each quote group independently. Use only quotes and locators in that group. '
    'Return JSON exactly {"a": <the above report for group a>, "b": <the above report for group b>}. '
    'An empty group yields unknown for both sides.'
)

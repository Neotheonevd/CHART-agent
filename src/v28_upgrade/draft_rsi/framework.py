"""Task-stream policy for the v28 comparison and its matched ablations."""
from collections import defaultdict
from copy import deepcopy

from draft_rsi.probe_skill import ProbeTrial
from v28_rsi.core import digest


class FrameworkTrial(ProbeTrial):
    """Keep role skill revisions separate from learned dispatch preferences."""

    def __init__(self, mode, initial_state):
        super().__init__(mode, initial_state)
        self.switches = deepcopy(initial_state['framework'])
        if set(self.switches) != {'contrast', 'planner', 'components'} or any(
                type(value) is not bool for value in self.switches.values()):
            raise ValueError('Expected three boolean ablation switches')
        if not self.schedule_reads or not self.expose_evidence:
            raise ValueError('Framework needs scheduled reads and independent evidence in every arm')
        self.route_history = defaultdict(lambda: [0, 0])
        self.execution = []
        self.skill_parent = self.active_hash
        self.initial_policy = deepcopy(self.active_policy)

    def plan(self, fact, *, shadow=False):
        plan = super().plan(fact, shadow=shadow)
        if not shadow and self.checking_draft(fact):
            return {'first':self.pending['parent'],'followup':self.pending['child']}
        if plan is None or shadow or not self.switches['planner'] or not plan['followup']:
            return plan
        kind = fact['kind']

        def value(action):
            hits, count = self.route_history[kind, digest(action)]
            return (hits + 1) / (count + 2)

        if value(plan['followup']) > value(plan['first']):
            return {'first': plan['followup'], 'followup': plan['first']}
        return plan

    def checking_draft(self, fact):
        return bool(getattr(self,'live_ablation',False) and self.pending
                    and self.pending['kind']==fact['kind'])

    def record_pair(self, receipt):
        parent = self.active_hash
        super().record_pair(receipt)
        if self.active_hash != parent:
            self.skill_parent = parent

    def observe(self, result):
        fact, dispatch = result['dispute'], result.get('dispatch')
        if not fact or not dispatch:
            return
        kind = fact['kind']
        steps = dispatch['steps']
        draft_test = dispatch.get('draft_test', False)
        report = result.get('probe_judgment') or {}
        locators = set()
        if report.get('separating'):
            for side in ('incumbent', 'alternative'):
                locators.update(report[f'{side}_locators'])
        for step, receipt in zip(steps, result['reads'], strict=True):
            action = step['skill']
            hits, count = self.route_history[kind, digest(action)]
            # Attribute utility to the quote named by independent evidence, not to a
            # token match or to the final attribution label.
            self.route_history[kind, digest(action)] = [hits + int(receipt.get('handle') in locators), count + 1]
        self.execution.append({'kind': kind, 'skill_hash': result['skill_hash'],
                               'parent_hash': self.skill_parent, 'actions': deepcopy(steps),
                               'updated_action_executed': not draft_test and any(step['skill'] not in (
                                   self.initial_policy['probes'][kind], self.initial_policy['followup_probes'][kind])
                                   for step in steps),
                               'draft_action_tested': draft_test,
                               'planner_reordered': not draft_test and steps[0]['skill'] != self.active_policy['probes'][kind],
                               'independent_separation': bool(locators)})
        if self.mode == 'fixed' or not self.switches['components'] or len(steps) < 2 or locators or self.pending:
            return
        # A witnessed two-probe failure proposes a different grounded read route.
        # The experimental arm deploys the structurally valid draft on later cases.
        # The paired evaluation, external to this policy, decides whether it helped.
        followup = self.active_policy['followup_probes'][kind]
        first = self.active_policy['probes'][kind]
        # Each operation retains distinct quote attribution in the planner ledger.
        routes = [dict(op=op, anchor=anchor, scope='full', required=True)
                  for op, anchor in (('read_original', 'requested'),
                                     ('failure_backtrace', 'failure'),
                                     ('tool_precondition', 'incumbent'))
                  if op != first['op']]
        tried = [draft['child'] for draft in self.drafts if draft['kind'] == kind]
        child = next((route for route in routes if route != followup and route not in tried), None)
        if child is None:
            return
        parent = self.active_hash
        if getattr(self, 'live_ablation', False):
            if followup is None:
                return
            entry = {'base_hash':parent,'kind':kind,'slot':'followup','parent':deepcopy(followup),'child':child,
                     'validation':'pending','activated':False,'pairs':[],'feedback':deepcopy(steps)}
            prior = [draft for draft in self.inherited_drafts if draft.get('kind')==kind]
            if prior:
                entry['inherits'] = digest(prior[-1])
            self.pending = entry
            self.drafts.append(entry)
            return
        draft = {'parent_hash': parent, 'kind': kind, 'old': deepcopy(followup),
                 'child': child, 'feedback': deepcopy(steps), 'activated': True}
        if self.inherited_drafts and self.inherited_drafts[-1].get('activated_hash') == parent:
            draft['inherits'] = self.inherited_drafts[-1]['activated_hash']
        self.active_policy = deepcopy(self.active_policy)
        self.active_policy['followup_probes'][kind] = child
        self.active_hash = digest(self.active_policy)
        self.skill_parent = parent
        self.updates += 1
        draft['activated_hash'] = self.active_hash
        self.drafts.append(draft)
        self.inherited_drafts.append(deepcopy(draft))

    def export(self):
        return dict(super().export(), framework=self.switches, execution=self.execution)

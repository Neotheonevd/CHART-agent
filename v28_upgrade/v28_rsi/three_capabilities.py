"""Three data-defined execution capabilities over the protected CoREx engine.

No model-written Python. A successor can change acquisition breadth, comparison
steps and repair search breadth, and append conditional procedural rules. Existing
DeclarativeEpisode supplies witnessed proposals and matched-budget admission.
Compilation/dispatch alone is never evidence of an RSI gain.
"""
import ast
import copy

from .capability_agent import CapabilityBundle, clean_learning_input
from .capability_seeds import seed_methods, method
from .core import canonical, digest
from .declarative_agent import DeclarativeEpisode
from .declarative_policy import DeclarativePolicy


SCHEMA = {
    'reader': {'read_limit': [0, 1, 2, 3, 4, 5, 6, 7, 8],
               'query_limit': [0, 1, 2, 3, 4], 'deduplicate': [False, True],
               'query_scope': ['initial', 'after_recorded_trial'], 'query_rounds': [1, 2, 3]},
    'judger': {'review_passes': [0, 1]},
    'repairer': {'candidate_limit': [1, 2, 3]},
}
LABELS = {'reader': 'evidence_acquisition', 'judger': 'causal_comparison',
          'repairer': 'repair_experiment_search'}
EXECUTION_CONTRACT = {
    'reader': 'read_limit/query_limit bound total reads. query_rounds=1 selects one batch without adapting to its results; query_rounds=2 or3 plans one query at a time and exposes each real result before the next selection, enabling discovery then dependent lookup. query_scope=initial queries the original snapshot; after_recorded_trial enables diagnose_after(query, known proposal_id), charging one replay plus one query. Advice DOES NOT enable disabled operations.',
    'judger': 'review_passes=0 runs one comparison; review_passes=1 actually runs a separate critique and revision, requiring two extra calls from the same budget.',
    'repairer': 'candidate_limit is the actual ask/evaluate loop bound. Each next candidate receives preceding real receipts. A rule saying try more candidates DOES NOT change a one-candidate loop.',
    'append_rules': 'Conditional model guidance only. It cannot enable a disabled tool, move a query to a repaired state, or change loop counts. Change the relevant execution parameter when the observed defect requires that operation. Do not claim a guidance change performs an operation absent from the adapter.',
    'evidence': 'Observed whole-plan failure does not erase measured state changes. Distinguish (a) confirmed changes, (b) unresolved goal, and (c) unknown marginal contribution of an individual action. Do not infer that all components were ineffective.'}


def _prompts(source):
    return [n.args[0].value for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == 'ask' and isinstance(n.args[0], ast.Constant)]


def _rules(config):
    return '\nAccumulated conditional procedures (source evidence and fixed contracts take precedence):\n' + '\n'.join(config['rules'])


def _skill(body, include_previous=False):
    # CapabilityEpisode.context already places the complete discovery packet in
    # task_input. Sending source_discovery again, legacy self-edit contracts and
    # executable source to every task model needlessly duplicates the evidence.
    # Keep all actual task input, prior observations, trials and role outputs.
    keys = ('phase','task_input','trials','observations','incumbent','role_results')
    if include_previous: keys += ('previous_analysis',)
    return method('    ctx = {key:ctx[key] for key in ' + repr(keys) + ' if key in ctx}\n' + body)


class ThreeCapabilityPolicy(DeclarativePolicy):
    """Immutable serializable versions; old rules survive every accepted delta."""

    def __init__(self, data):
        clean_learning_input(data)
        if not isinstance(data, dict) or set(data) != {'version', 'capabilities', 'lineage'}:
            raise ValueError('Invalid three-capability policy')
        if type(data['version']) is not int or data['version'] != 5:
            raise ValueError('Unsupported capability version')
        if set(data['capabilities']) != set(SCHEMA):
            raise ValueError('Exactly three capabilities are editable')
        for role, fields in SCHEMA.items():
            config = data['capabilities'][role]
            if set(config) != set(fields) | {'rules'}:
                raise ValueError('Unknown capability field')
            for name, choices in fields.items():
                value = config[name]
                if not any(type(value) is type(c) and value == c for c in choices):
                    raise ValueError('Out-of-range capability parameter: ' + name)
            rules = config['rules']
            if (not isinstance(rules, list) or len(rules) > 24 or
                    any(not isinstance(r, str) or not r.strip() or len(r) > 500 for r in rules)):
                raise ValueError('Bounded accumulated rules required')
            if sum(len(r) for r in rules) > 4000:
                raise ValueError('Active accumulated procedures exceed 4000 characters')
        if not isinstance(data['lineage'], list) or any(not isinstance(e, dict) for e in data['lineage']):
            raise ValueError('Invalid lineage')
        object.__setattr__(self, '_json', canonical(data))

    @classmethod
    def seed(cls):
        return cls({'version': 5, 'capabilities': {
            'reader': {'read_limit': 3, 'query_limit': 2, 'deduplicate': True, 'query_scope': 'initial', 'query_rounds': 1, 'rules': []},
            'judger': {'review_passes': 0, 'rules': []},
            'repairer': {'candidate_limit': 1, 'rules': []}}, 'lineage': []})

    @staticmethod
    def editable_schema():
        return {role: dict(copy.deepcopy(fields), append_rules='0..4 conditional procedures, each <=500 chars; retained cumulatively, <=24 rules / 4000 total chars')
                for role, fields in SCHEMA.items()}

    def apply(self, raw, *, meta=False):
        clean_learning_input(raw)
        allowed = {'target', 'updates', 'defect', 'evidence_refs', 'expected_effect', 'experience', 'reason'}
        if not isinstance(raw, dict) or set(raw) - allowed or not isinstance(raw.get('updates'), dict):
            raise ValueError('Only structured capability deltas are accepted')
        if not raw['updates']:
            return None
        if meta:
            raise ValueError('This configuration evolves three task capabilities, not arbitrary updater code')
        target, updates = raw.get('target'), copy.deepcopy(raw['updates'])
        if target not in SCHEMA or set(updates) - (set(SCHEMA[target]) | {'append_rules'}):
            raise ValueError('Unknown evolution target or field')
        for field in ('defect', 'expected_effect'):
            if not isinstance(raw.get(field), str) or not 1 <= len(raw[field].strip()) <= 2000:
                raise ValueError('A falsifiable process defect and expected effect are required')
        refs = raw.get('evidence_refs')
        if not isinstance(refs, list) or not 1 <= len(refs) <= 12 or any(not isinstance(r, str) or not r for r in refs):
            raise ValueError('Actual process witness references required')
        additions = updates.pop('append_rules', [])
        if not isinstance(additions, list) or len(additions) > 4:
            raise ValueError('Append at most four rules')
        data = self.export()
        config = data['capabilities'][target]
        config.update(updates)
        for rule in additions:
            if rule not in config['rules']:
                config['rules'].append(rule)
        if data['capabilities'] == self.export()['capabilities']:
            return None
        data['lineage'].append({'parent_policy': self.policy_hash, 'target': target,
            'evidence_refs': list(refs), 'defect': raw['defect'], 'expected_effect': raw['expected_effect']})
        return type(self)(data)

    def compile(self):
        configs = self.export()['capabilities']
        sources = seed_methods()
        read = configs['reader']
        prompts = _prompts(sources['reader'])
        # ast.walk order is not control-flow order; identify the stable contracts.
        diagnosis = next(p for p in prompts if 'read_ids' in p) + _rules(read)
        repair = next(p for p in prompts if 'queries:' in p).replace('up to two', 'up to ' + str(read['query_limit'])) + _rules(read)
        repair += (' Use previous_analysis as fallible requests for evidence, never as observed facts. '
                   'Tool identifiers must come from user-provided requirements or successful current-environment '
                   'tool results, not schema examples, previous diagnoses, failed lookups or guesses. '
                   'If identifiers are unknown, choose a documented discovery tool using known public information '
                   'before any dependent query. Do not invent customer/account/line/app identifiers.')
        if read['query_rounds'] > 1:
            repair += (' This is sequential acquisition: select at most ONE query now. Inspect current_readings '
                       'before selecting the next query; use actual discovery results for dependent arguments.')
        if read['query_scope'] == 'after_recorded_trial':
            repair += (' Queries may run after a known recorded repair, rather than on the initial snapshot. '
                       'Additionally return proposal_id: an existing complete trial proposal_id from trials, '
                       'or null for an initial-state query. Prefer a goal-discriminating post-repair query '
                       'when observed initial blockers cleared but the goal is still unmet. Each new '
                       'post-repair query costs one replay AND one diagnostic query. Never invent an ID.')
        sources['reader'] = _skill(f'''    if ctx["phase"] == "diagnosis":
        selection = api.ask({diagnosis!r}, ctx)
        if not isinstance(selection.get("read_ids"),list):
            return {{"error":{{"type":"ReaderOutputContract","message":"Expected read_ids list, not source code or a method update"}}}}
        chosen = []
        for item in selection.get("read_ids", []):
            if not {read['deduplicate']!r} or item not in chosen:
                chosen.append(item)
        sources = api.read(chosen[:{read['read_limit']}]) if chosen[:{read['read_limit']}] else []
        return {{"selection":selection,"original_sources":sources}}
    selection = {{"queries":[],"reason":"No diagnostic query selected"}}
    selections = []
    completed = []
    readings = []
    for query_round in range({read['query_rounds']}):
        remaining = {read['query_limit']} - len(completed)
        if remaining <= 0 or api.budget()["model_calls"] <= 0 or api.budget()["diagnostic_queries"] <= 0:
            break
        payload = dict(ctx)
        if query_round > 0:
            payload["current_readings"] = readings
            payload["remaining_query_slots"] = remaining
        selection = api.ask({repair!r}, payload)
        selections.append(selection)
        if not isinstance(selection.get("queries"),list):
            return {{"error":{{"type":"ReaderOutputContract","message":"Expected queries list, not source code or a method update"}}}}
        proposal_id = selection.get("proposal_id") if {read['query_scope'] == 'after_recorded_trial'!r} else None
        if proposal_id and not any(t.get("proposal_id") == proposal_id for t in ctx.get("trials",[])):
            return {{"error":{{"type":"ProbeScopeError","message":"Only an actual recorded repair may be queried"}}}}
        chosen = []
        for query in selection.get("queries", []):
            identity = {{"query":query,"proposal_id":proposal_id}}
            if not {read['deduplicate']!r} or (identity not in completed and query not in chosen):
                chosen.append(query)
        width = 1 if {read['query_rounds'] > 1!r} else remaining
        if not chosen:
            break
        for query in chosen[:min(width,remaining)]:
            if api.budget()["diagnostic_queries"] <= 0:
                break
            if proposal_id:
                if api.budget()["replays"] <= 0:
                    break
                observation = api.diagnose_after(query,proposal_id)
                readings.append({{"query":query,"proposal_id":proposal_id,"observation":observation}})
            else:
                observation = api.diagnose(query)
                readings.append({{"query":query,"observation":observation}})
            completed.append({{"query":query,"proposal_id":proposal_id}})
    return {{"selection":selection,"selections":selections,"readings":readings}}
''', include_previous=True)
        judge = configs['judger']
        contracts = _prompts(sources['judger'])
        diagnosis = next(p for p in contracts if 'patch:' in p) + _rules(judge)
        repair = next(p for p in contracts if 'priorities:' in p) + _rules(judge)
        sources['judger'] = _skill(f'''    contract = {diagnosis!r} if ctx["phase"] == "diagnosis" else {repair!r}
    draft = api.ask(contract, ctx)
    for review in range({judge['review_passes']}):
        if api.budget()["model_calls"] < 2:
            break
        critique = api.ask("Compare the draft with its strongest competing causal explanation. Return discriminating_predictions, supporting_source_refs, contradicting_source_refs, unresolved_tests. An unperformed test is not evidence; whole-plan failure gives no component credit.", {{"context":ctx,"draft":draft}})
        draft = api.ask(contract, {{"context":ctx,"draft":draft,"fallible_comparison":critique}})
    return draft
''')
        repair_config = configs['repairer']
        contract = _prompts(sources['repairer'])[0] + _rules(repair_config)
        sources['repairer'] = _skill(f'''    attempts = []
    seen = [t.get("proposal",{{}}).get("changes") for t in ctx.get("trials",[])]
    best = {{}}
    best_rank = None
    for index in range({repair_config['candidate_limit']}):
        if api.budget()["model_calls"] <= 0 or api.budget()["replays"] <= 0:
            break
        proposal = api.ask({contract!r}, {{"context":ctx,"current_search_receipts":attempts,"already_tested_ordered_plans":seen}})
        if proposal.get("abstain"):
            break
        plan = proposal.get("changes")
        if not isinstance(plan,list) or plan in seen:
            attempts.append({{"proposal":proposal,"status":"invalid_or_duplicate"}})
            continue
        seen.append(plan)
        receipt = api.evaluate(proposal)
        attempts.append(receipt)
        outcome = receipt.get("outcome",{{}})
        error = outcome.get("absolute_error")
        if isinstance(error,(int,float)) and not receipt.get("error"):
            rank = (not outcome.get("success",False), error, len(plan))
            if (best_rank is None or rank < best_rank) and receipt.get("proposal_id"):
                best = receipt
                best_rank = rank
        if outcome.get("success"):
            return receipt
    if best:
        return best
    return {{"abstain":True,"reason":"No new valid executed repair candidate; preserve incumbent","search_receipts":attempts}}
''')
        prompt = ('Improve exactly one of three execution capabilities from actual process witnesses. '
                  'The historical agents in an attribution log are NOT the current Reader/Judger. '
                  'For diagnosis, improve how CoREx identifies the existing failure in a FIXED log; '
                  'do not propose how the historical task agent should do its original job or seek new web evidence. '
                  'For repair, learn how the CURRENT method selects diagnostics and actual interventions. '
                  'Reader query_scope=initial always queries the original snapshot; '
                  'after_recorded_trial allows queries after a verified known plan and charges replay/query budgets. '
                  'Return {target,updates,defect,evidence_refs,expected_effect}; evidence_refs must be '
                  'observed_process.events.record_hash values. Follow editable_schema. append_rules '
                  'accumulates conditional procedures; never replace old rules or store task/entity '
                  'identifiers, tool arguments, gold labels or a solved repair plan. Changing breadth '
                  'uses the SAME externally enforced budget, not extra budget. Source evidence wins '
                  'over learned advice. A candidate is a hypothesis, not measured improvement. '
                  'If no supported change exists return {updates:{},reason:string}.')
        modifier = ('def improve(ctx, api):\n    return api.ask(' + repr(prompt) + ', ctx)\n'
                    '\ndef revise(ctx, api):\n    return {"updates":{},"reason":"Three task capabilities only"}\n')
        return CapabilityBundle(**sources, modifier=modifier)


class ThreeCapabilityEpisode(DeclarativeEpisode):
    """Drop-in episode: same actual APIs, budgets, admission and lineage audits."""
    def __init__(self, engine, policy=None, **kwargs):
        if policy is not None and not isinstance(policy, ThreeCapabilityPolicy):
            raise TypeError('Three-capability policy required')
        super().__init__(engine, policy or ThreeCapabilityPolicy.seed(), **kwargs)
        self.candidate_attempts = []

    def context(self):
        context = super().context()
        if self.engine.phase == 'repair':
            previous = {}
            for event in reversed(self.engine.records):
                if (event.get('stage') == 'capability_execution'
                        and event.get('role') in ('relations','judger')
                        and event['role'] not in previous and not event.get('error')
                        and not event.get('result', {}).get('error')):
                    previous[event['role']] = copy.deepcopy(event.get('result', {}))
                if len(previous) == 2: break
            context['previous_analysis'] = previous
        return context

    def learning_schema(self):
        schema = self.policy.editable_schema()
        if self.engine.phase == 'diagnosis':
            schema.pop('repairer')
        return schema

    def propose(self, observed_process=None, experience=(), **kwargs):
        packet = copy.deepcopy(self.process_feedback() if observed_process is None else observed_process)
        packet['capability_execution_contract'] = copy.deepcopy(EXECUTION_CONTRACT)
        packet['previous_actual_candidate_tests'] = copy.deepcopy(self.candidate_attempts)
        return super().propose(packet, experience, **kwargs)

    def test_candidate(self, candidate, factory):
        policy = self.policy_for(candidate)
        result = super().test_candidate(candidate, factory)
        self.candidate_attempts.append({
            'candidate_policy': policy.export(),
            **{key: copy.deepcopy(result.get(key)) for key in
               ('accepted', 'changed_executed_roles', 'old_quality', 'new_quality', 'cost')}})
        return result

    def report(self):
        result = super().report()
        result['evolvable_capabilities'] = copy.deepcopy(LABELS)
        result['interpretation'] = 'Execution wiring only; gains require matched-budget evaluation.'
        return result

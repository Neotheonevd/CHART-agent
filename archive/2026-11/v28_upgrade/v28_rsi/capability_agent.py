"""Executable role-method learning on two timescales, over the existing engine.

Nothing here edits the v28 baseline, tools, evaluator or external resource caps.
Task findings stay in the engine. Only validated methods may be inherited.
"""
import copy
from dataclasses import dataclass

from .capability_seeds import ROLES, seed_methods, seed_modifier
from .core import digest, reject_gold
from .program_agent import InvocationAPI, bounded_proposal_feedback
from .program_runtime import ImprovementProgram, ProgramError
from .query_bindings import unbound_query_fields


def clean_learning_input(value):
    reject_gold(value)
    forbidden = {'task_id', 'case_id', 'task_key', 'accepted_answer', 'gold', 'hidden_assertions'}
    if isinstance(value, dict):
        if forbidden.intersection(value):
            raise ValueError('Host-only task identity or evaluator data in learning input')
        for child in value.values():
            clean_learning_input(child)
    elif isinstance(value, list):
        for child in value:
            clean_learning_input(child)
    return copy.deepcopy(value)


@dataclass(frozen=True)
class CapabilityBundle:
    """Serialization returns copies; contained programs run in the bounded VM."""
    reader: str
    relations: str
    judger: str
    repairer: str
    modifier: str

    def __post_init__(self):
        for name, source in self.sources().items():
            parsed = ImprovementProgram(source)
            if not parsed.task_depends_on_input():
                raise ValueError('Input-dependent capability required: ' + name)

    def sources(self):
        return {name: getattr(self, name) for name in (*ROLES, 'modifier')}

    @property
    def hash(self):
        return digest(self.sources())

    @classmethod
    def seed(cls):
        return cls(**seed_methods(), modifier=seed_modifier())

    def edit_role(self, role, source):
        if role not in ROLES:
            raise ValueError('Unknown task capability')
        old, new = ImprovementProgram(getattr(self, role)), ImprovementProgram(source)
        if old.function_hash('revise') != new.function_hash('revise'):
            raise ValueError('Role edit cannot alter the separate learning procedure')
        if old.function_hash('improve') == new.function_hash('improve'):
            raise ValueError('No executable role-method change')
        return CapabilityBundle(**dict(self.sources(), **{role: source}))

    def edit_modifier(self, source):
        old, new = ImprovementProgram(self.modifier), ImprovementProgram(source)
        if all(old.function_hash(f) == new.function_hash(f) for f in ('improve', 'revise')):
            raise ValueError('No executable learning-method change')
        return CapabilityBundle(**dict(self.sources(), modifier=source))


ALLOWED = {
    'reader': {'ask', 'read', 'diagnose', 'diagnose_after', 'budget', 'acquire_action'},
    'relations': {'ask', 'budget', 'test_action', 'test_source'},
    'judger': {'ask', 'budget', 'read', 'test_source'},
    'repairer': {'ask', 'budget', 'evaluate', 'diagnose_after', 'test_action'},
    'modifier': {'ask', 'budget'},
}


class SkillAPI:
    def __init__(self, inner, role):
        self.inner = inner
        self.role = role
        self.public_methods = ALLOWED[role]

    def __getattr__(self, name):
        if name not in self.public_methods:
            raise ProgramError('API unavailable to this capability: ' + name)
        if self.role == 'reader' and name in {'diagnose', 'diagnose_after'}:
            def grounded(query, *args):
                missing = unbound_query_fields(self.inner.agent, query)
                if missing:
                    if self.inner.budget()['diagnostic_queries'] <= 0 or self.inner.diagnostic_queries >= 8:
                        raise ProgramError('Diagnostic attempt budget exhausted')
                    self.inner.diagnostic_queries += 1
                    self.inner.agent.diagnostic_queries += 1
                    result = {'query_error': 'Unobserved identifier arguments: ' + ', '.join(missing) +
                        '. Use a documented discovery query with public anchors first; do not copy schema examples.',
                        'scope': 'host_argument_validation', 'not_executed': True}
                    self.inner.agent.records.append({'stage': 'query_argument_rejection',
                        'query': copy.deepcopy(query), 'argument_fields': missing,
                        'program_hash': self.inner.program.hash, 'mode': self.inner.stage,
                        'result': copy.deepcopy(result), 'world_observation': False})
                    return result
                return getattr(self.inner, name)(query, *args)
            return grounded
        return getattr(self.inner, name)


def behavior(records):
    """Actual requests/executions, excluding source/lineage tags and self-claims."""
    rows = []
    for record in records:
        if 'request' in record:
            rows.append({'request': record['request']})
        elif record.get('stage') == 'actual_evaluation':
            receipt = record['receipt']
            rows.append({'proposal': receipt.get('proposal'), 'outcome': receipt.get('outcome')})
        elif record.get('stage') in {'read_only_tool_observation', 'post_intervention_observation',
                                     'original_source_read', 'source_action_acquisition', 'source_contrast'}:
            rows.append({k: copy.deepcopy(v) for k, v in record.items()
                         if k not in {'mode', 'program_hash'}})
    return rows


def observed_quality(engine):
    """Use all already observed goals; never hide them behind aggregate rank."""
    receipts = [engine.incumbent, *engine.trials]
    receipts.extend(row['receipt'] for row in engine.records if row.get('stage') == 'actual_evaluation')
    valid = [r for r in receipts if isinstance(r, dict) and not r.get('error')]
    if engine.phase == 'repair':
        from .meta_utility import goal_deficit
        goals = [goal_deficit(r) for r in valid]
        return {'success': any(r.get('outcome', {}).get('success') is True for r in valid),
                'loss': min((g for g in goals if g is not None), default=None),
                'metric': 'observed_development_goal_deficit'}
    values = [r.get('outcome', {}).get('proxy_loss') for r in valid]
    return {'success': False, 'loss': min((v for v in values if type(v) in (int, float)), default=None),
            'metric': 'source_review_proxy_not_attribution_accuracy'}


class CapabilityEpisode:
    def __init__(self, engine, bundle, *, task_key, split, namespace, within=True, recursive=True):
        if split not in {'train', 'development_validation', 'test'}:
            raise ValueError('Declare the task split')
        if not isinstance(bundle, CapabilityBundle):
            raise TypeError('An executable capability bundle is required')
        self.engine, self.bundle = engine, bundle
        self.task_key, self.split, self.namespace = task_key, split, namespace
        self.within, self.recursive = within, recursive
        self.initial_bundle_hash = bundle.hash
        self.start = len(engine.records)
        self.start_cost = self.cost()
        self.start_state_hash = self.checkpoint_hash()
        self.initial_quality = observed_quality(engine)
        self.limits = {'model_calls': engine.max_calls - engine.calls,
                       'replays': engine.max_replays - engine.replays,
                       'queries': engine.max_queries - engine.diagnostic_queries,
                       'tokens': (getattr(engine.provider.config, 'max_total_tokens') - engine.logical_tokens
                                  if getattr(getattr(engine.provider, 'config', None), 'max_total_tokens', None) is not None else None)}
        self.rounds = 0

    def context(self):
        ctx = self.engine.context()
        # The legacy outer program is historical, not the new current skill.
        ctx.get('process_summary', {}).pop('self_process_events', None)
        if self.engine.phase == 'diagnosis' and self.engine.evidence_feedback:
            packet = ctx['source_discovery']
            ctx.update(task_input=copy.deepcopy(packet), trajectory=[], observations=[],
                trials=[{'proposal': t.get('proposal'), 'outcome': {k: t.get('outcome', {}).get(k)
                        for k in ('proxy_loss', 'point_changed')}} for t in ctx['trials']],
                incumbent={'outcome': {'decision': packet['current_decision']}})
        ctx.pop('source', None)
        return ctx

    def cost(self):
        return {'model_calls': self.engine.calls, 'tokens': self.engine.logical_tokens,
                'replays': self.engine.replays, 'queries': self.engine.diagnostic_queries}

    def checkpoint_hash(self):
        public = self.context()
        for key in ('remaining_model_calls', 'remaining_replays', 'remaining_diagnostic_queries'):
            public.pop(key, None)
        return digest({'context': public, 'prefix_records': self.engine.records})

    def remaining(self):
        used = {k: self.cost()[k] - self.start_cost[k] for k in self.start_cost}
        return {k: (self.limits[k] - used[k] if self.limits[k] is not None else None)
                for k in self.limits}

    def execute(self, role, ctx, function='improve'):
        source = getattr(self.bundle, role)
        method = ImprovementProgram(source)
        self.engine.programs[method.hash] = method.source
        local = copy.deepcopy(ctx)
        local['source'] = source
        api = InvocationAPI(self.engine, method, 'capability:' + role,
                            context=local, function=function, observations=local.get('observations', []))
        start, before = len(self.engine.records), self.cost()
        entry = {'stage': 'capability_execution', 'role': role, 'function': function,
                 'program_hash': method.hash, 'function_hash': method.function_hash(function),
                 'bundle_hash': self.bundle.hash, 'context_hash': digest(local)}
        self.engine.records.append(entry)
        try:
            result = method.run(function, local, SkillAPI(api, role), steps=60000)
            if not isinstance(result, dict):
                raise ProgramError('Capability must return a JSON object')
            entry['result'] = copy.deepcopy(result)
        except Exception as exc:
            entry.update(error_type=type(exc).__name__, error=str(exc)[:800])
            if getattr(self.engine.provider, 'blocked_unknown', False):
                raise
            result = {'error': {'type': type(exc).__name__, 'message': str(exc)[:800]}}
        finally:
            entry['cost'] = {k: self.cost()[k] - before[k] for k in before}
            entry['behavior_hash'] = digest(behavior(self.engine.records[start + 1:]))
            self.engine.preserve_tested_results(start)
        return result

    def run_round(self):
        if self.engine.phase == 'repair' and self.engine.incumbent['outcome'].get('success'):
            return copy.deepcopy(self.engine.incumbent)
        outputs = {}
        order = ROLES if self.engine.phase == 'repair' else ROLES[:3]
        for role in order:
            ctx = self.context()
            ctx['role_results'] = copy.deepcopy(outputs)
            outputs[role] = self.execute(role, ctx)
            if outputs[role].get('error'):
                return outputs[role]
            if self.engine.phase == 'repair' and self.engine.incumbent['outcome'].get('success'):
                return copy.deepcopy(self.engine.incumbent)
        final_role = 'repairer' if self.engine.phase == 'repair' else 'judger'
        proposal = outputs[final_role]
        method = ImprovementProgram(getattr(self.bundle, final_role))
        ctx = self.context()
        api = InvocationAPI(self.engine, method, 'capability:protected_evaluation', context=ctx)
        start = len(self.engine.records)
        try:
            if 'proposal_id' in proposal:
                receipt = next((copy.deepcopy(row['receipt']) for row in self.engine.records
                                if row.get('stage') == 'actual_evaluation'
                                and row['receipt'].get('proposal_id') == proposal['proposal_id']), None)
                if receipt is None:
                    raise ProgramError('Only a genuinely executed proposal can be returned')
            else:
                receipt = api.evaluate(proposal)
            self.engine.commit(receipt)
        except Exception as exc:
            self.engine.records.append({'stage': 'capability_evaluation_failure', 'role': final_role,
                                        'error_type': type(exc).__name__, 'error': str(exc)[:800]})
            if getattr(self.engine.provider, 'blocked_unknown', False):
                raise
            receipt = {'error': {'type': type(exc).__name__, 'message': str(exc)[:800]}}
        finally:
            self.engine.preserve_tested_results(start)
        self.rounds += 1
        return receipt

    def process_feedback(self, maximum=8, *, include_prior=False):
        """Actual bounded observations; never prefill a supposed process cause."""
        if not 1 <= maximum <= 12:
            raise ValueError('Bounded process feedback required')
        events = []
        beginning = 0 if include_prior else self.start
        for i, row in enumerate(self.engine.records[beginning:], beginning):
            stage = row.get('stage')
            if stage == 'capability_execution':
                item = {k: copy.deepcopy(row[k]) for k in
                    ('stage', 'role', 'function', 'program_hash', 'function_hash', 'result',
                     'error_type', 'error', 'cost') if k in row}
            elif stage in {'actual_evaluation', 'read_only_tool_observation', 'post_intervention_observation',
                           'source_action_acquisition', 'source_contrast', 'capability_candidate_rejected'}:
                item = {k: copy.deepcopy(v) for k, v in row.items()
                        if k not in {'context', 'request', 'task_id', 'case_id'}}
            else:
                continue
            retained, truncated = bounded_proposal_feedback(item)
            events.append({'record_index': i, 'record_hash': digest(row),
                           'observed_event': retained, 'truncated': truncated})
        return {'events': events[-maximum:], 'observed_quality': observed_quality(self.engine),
                'scope': 'Actual role outputs and executions. Hypotheses are fallible; task failure alone does not establish a method defect. Loss is lower-is-better; no attribution gold is provided.'}

    def propose(self, observed_process=None, experience=(), *, meta=False, between_tasks=False):
        if (not self.within and not between_tasks) or (meta and not self.recursive):
            return None, {'deferred': True, 'reason': 'This evolution axis is disabled'}
        if between_tasks and self.split != 'train':
            raise ValueError('Between-task learning uses training experience only')
        if not between_tasks and self.engine.phase == 'repair' and self.engine.incumbent['outcome'].get('success'):
            return None, {'deferred': True, 'reason': 'The task already has a verified successful repair'}
        if observed_process is None:
            observed_process = self.process_feedback()
        ctx = clean_learning_input({'phase': 'self', 'methods': {r: getattr(self.bundle, r) for r in ROLES},
            'modifier_source': self.bundle.modifier, 'observed_process': observed_process,
            'prior_method_experience': list(experience),
            'capability_api': {r:sorted(ALLOWED[r]) for r in (*ROLES,'modifier')},
            'method_contract': 'Each role source contains only improve(ctx,api) and the unchanged revise(ctx,api). No imports/exec/files. improve returns a JSON dict. ctx has phase, task_input, trials, observations, incumbent and role_results (earlier roles in this round only). trials is a list of receipts: each repair plan is trial.proposal.changes, NOT trial.changes. Each outcome includes success, absolute_error, errors and actual public_diagnostics. The protected evaluator already caches identical ORDERED plans: repeated evaluation costs ZERO new environment replays. Repeated model planning may waste model calls, but a dedup/abstention alone is not new task utility. Different action order can have different effects; do not sort plans into false equivalence. api.ask takes (system_string,payload_dict); budget returns model_calls,replays,diagnostic_queries. diagnose takes {requestor,name,arguments}; read takes a list of visible original IDs. test_action takes a previously recorded clean ordered plan and deletion index. Do not invent API methods, supported evidence, task identities or fixed repair answers.'})
        raw = self.execute('modifier', ctx, 'revise' if meta else 'improve')
        if raw.get('source') is None or raw.get('error'):
            return None, raw
        try:
            candidate = self.bundle.edit_modifier(raw['source']) if meta else self.bundle.edit_role(raw.get('role'), raw['source'])
        except (ValueError, TypeError) as exc:
            self.engine.records.append({'stage': 'capability_candidate_rejected',
                'parent_bundle': self.bundle.hash, 'raw_output_hash': digest(raw), 'error': str(exc)})
            return None, dict(raw, rejection=str(exc))
        self.engine.records.append({'stage': 'capability_candidate_generated',
            'parent_bundle': self.bundle.hash, 'candidate_bundle': candidate.hash,
            'learning_procedure_hash': ImprovementProgram(self.bundle.modifier).hash,
            'learning_function': 'revise' if meta else 'improve', 'meta': meta,
            'raw_output_hash': digest(raw), 'between_tasks': between_tasks})
        return candidate, raw

    def proposal_origin(self, candidate):
        for i in reversed(range(self.start, len(self.engine.records))):
            event = self.engine.records[i]
            if (event.get('stage') == 'capability_candidate_generated'
                    and event.get('candidate_bundle') == candidate.hash):
                execution = next((r for r in reversed(self.engine.records[self.start:i])
                    if r.get('stage') == 'capability_execution' and r.get('role') == 'modifier'
                    and r.get('function') == event['learning_function']
                    and r.get('program_hash') == event['learning_procedure_hash'] and not r.get('error')), None)
                if execution is not None:
                    return {'kind': 'executed_learning_procedure', 'task_key': self.task_key, 'split': self.split,
                        'namespace': self.namespace, 'initial_bundle': self.initial_bundle_hash,
                        **copy.deepcopy(event), 'execution_record_hash': digest(execution),
                        'learning_cost': copy.deepcopy(execution['cost'])}
        raise ValueError('Candidate has no actually executed learning-procedure origin')

    def install(self, candidate, trial, *, evaluated_episodes=None, generation_episodes=None):
        if not self.within:
            raise ValueError('Within-task evolution is disabled')
        if (trial.get('old_bundle') != self.bundle.hash
                or trial.get('new_bundle') != candidate.hash or trial.get('task_key') != self.task_key
                or trial.get('namespace') != self.namespace):
            raise ValueError('No matched, executed utility evidence for this update')
        if evaluated_episodes is None:
            raise ValueError('Executed branch objects are required to charge costs and retain real findings')
        old, new = evaluated_episodes
        meta = generation_episodes is not None
        recalculated = compare_reports(old.report(), new.report(),
            old.bundle if meta else self.bundle, new.bundle if meta else candidate)
        expected = trial.get('descendant_trial') if meta else trial
        state_hash = trial.get('support_state_hash') if meta else trial['start_state_hash']
        if digest(recalculated) != digest(expected) or state_hash != self.checkpoint_hash():
            raise ValueError('Branch evidence differs from this exact pre-update state')
        if meta:
            old_gen, new_gen = generation_episodes
            if (old_gen.bundle.hash != self.bundle.hash or new_gen.bundle.hash != candidate.hash
                    or digest(old_gen.report()) != trial.get('old_generation_report_hash')
                    or digest(new_gen.report()) != trial.get('new_generation_report_hash')):
                raise ValueError('Learning-procedure execution evidence differs')
            expected_cost = {label: {k: gen.report()['cost'][k] + task.report()['cost'][k] for k in self.cost()}
                for label, gen, task in (('old',old_gen,old),('new',new_gen,new))}
            if expected_cost != trial['cost']:
                raise ValueError('Modifier validation omitted generation costs')
        charged = {k: trial['cost']['old'][k] + trial['cost']['new'][k] for k in self.cost()}
        if any(self.remaining()[k] is None or charged[k] > self.remaining()[k] for k in charged):
            raise ValueError('Validation costs exceed the remaining task budget')
        for tested in (old, new):
            for key, state in tested.engine.receipt_states.items():
                state.verify_invariants()
                if (self.engine.checkpoint is not None
                        and state._source_hash != self.engine.checkpoint._source_hash):
                    raise ValueError('A validation branch changed original source facts')
        self.engine.calls += charged['model_calls']
        self.engine.logical_tokens += charged['tokens']
        self.engine.replays += charged['replays']
        self.engine.diagnostic_queries += charged['queries']
        start = len(self.engine.records)
        for tested in (old, new):
            self.engine.programs.update(tested.engine.programs)
            for key, state in tested.engine.receipt_states.items():
                self.engine.receipt_states[key] = state.clone()
            self.engine.records.extend(copy.deepcopy(row) for row in tested.report()['records']
                if row.get('stage') in {'actual_evaluation', 'read_only_tool_observation',
                    'post_intervention_observation', 'source_action_acquisition', 'source_contrast'})
        self.engine.preserve_tested_results(start)
        if trial['accepted']:
            self.bundle = candidate
        self.engine.records.append({'stage': 'capability_update_validation', 'bundle_hash': self.bundle.hash,
            'admitted': trial['accepted'], 'trial_hash': digest(trial), 'charged_validation_cost': charged})

    def test_candidate(self, candidate, factory):
        """Reserve both matched probes inside this episode's existing ceilings.

        factory(source_episode, bundle, suffix_limits, label) must return a fork
        of the source checkpoint with the declared hard limits and a guarded
        provider. It can use ResponseBank for identical request occurrences.
        """
        if not self.within:
            raise ValueError('Within-task evolution is disabled')
        remaining = self.remaining()
        if any(v is None or v < 0 for v in remaining.values()):
            raise ValueError('Declare finite remaining resources before testing')
        allowance = {key: value // 2 for key, value in remaining.items()}
        old, new = factory(self, self.bundle, allowance, 'old'), factory(self, candidate, allowance, 'new')
        for branch in (old, new):
            if branch.start_state_hash != self.checkpoint_hash() or branch.limits != allowance:
                raise ValueError('Factory did not restore the same checkpoint and bounded suffix')
        for branch in (old,new):
            try:
                branch.run_round()
            except Exception as exc:
                branch.engine.records.append({'stage':'capability_validation_interrupted',
                    'error_type':type(exc).__name__,'error':str(exc)[:600]})
                # No retry: completed observations are retained and costs are
                # still debited. An unresolved request cannot earn gain credit.
        trial = compare_reports(old.report(), new.report(), self.bundle, candidate)
        self.install(candidate, trial, evaluated_episodes=(old, new))
        return trial

    def test_modifier(self, candidate, factory, observed_process=None, experience=()):
        """Test a successor learner through the next methods it actually creates."""
        if not self.within or not self.recursive:
            raise ValueError('Within-task recursive updates are disabled')
        remaining = self.remaining()
        if any(v is None or v < 0 for v in remaining.values()):
            raise ValueError('Declare finite remaining resources before testing')
        generation_limits = {k: v//4 for k,v in remaining.items()}
        generation_limits.update(replays=0, queries=0)
        task_limits = {k: v//4 for k,v in remaining.items()}
        task_limits.update(replays=remaining['replays']//2, queries=remaining['queries']//2)
        generation, tasks = [], []
        def construct(b, *, learning):
            group, limits = (generation,generation_limits) if learning else (tasks,task_limits)
            label = ('meta_generation_' if learning else 'meta_task_') + ('old' if not group else 'new')
            branch = factory(self, b, limits, label)
            if branch.start_state_hash != self.checkpoint_hash() or branch.limits != limits:
                raise ValueError('Factory did not restore a bounded common checkpoint')
            group.append(branch)
            return branch
        trial = compare_update_procedures(self.bundle, candidate,
            lambda b: construct(b,learning=True), lambda b: construct(b,learning=False),
            self.process_feedback() if observed_process is None else observed_process, experience)
        self.install(candidate, trial, evaluated_episodes=tuple(tasks), generation_episodes=tuple(generation))
        return trial

    def report(self):
        return {'task_key': self.task_key, 'split': self.split, 'namespace': self.namespace,
                'initial_bundle': self.initial_bundle_hash, 'executed_bundle': self.bundle.hash,
                'start_state_hash': self.start_state_hash, 'limits': copy.deepcopy(self.limits),
                'initial_quality': copy.deepcopy(self.initial_quality), 'quality': observed_quality(self.engine),
                'cost': {k: self.cost()[k] - self.start_cost[k] for k in self.start_cost},
                'records': copy.deepcopy(self.engine.records[self.start:]),
                'behavior_hash': digest(behavior(self.engine.records[self.start:])),
                'availability': 'unknown_request' if getattr(self.engine.provider,'blocked_unknown',False) else 'complete',
                'interpretation': 'Role execution and task feedback, not an official accuracy or RSI result.'}


def fork_episode(source, bundle, provider, *, limits, env=None):
    """Restore pure agent state while keeping real providers/environments separate."""
    if source.engine.phase == 'repair' and (env is None or env is source.engine.env):
        raise ValueError('A separate original-snapshot environment is required')
    engine = copy.copy(source.engine)
    for key, value in source.engine.__dict__.items():
        if key not in {'provider', 'env', 'checkpoint_callback'}:
            setattr(engine, key, copy.deepcopy(value))
    engine.provider, engine.env, engine.checkpoint_callback = provider, env, None
    engine.max_calls = engine.calls + limits['model_calls']
    engine.max_replays = engine.replays + limits['replays']
    engine.max_queries = engine.diagnostic_queries + limits['queries']
    engine.local_call_ceiling = engine.local_replay_ceiling = engine.local_query_ceiling = None
    cap = getattr(getattr(provider, 'config', None), 'max_total_tokens', None)
    if cap != engine.logical_tokens + limits['tokens']:
        raise ValueError('Provider token ceiling must include prefix plus this bounded suffix')
    if engine.phase == 'repair' and (env.public_instructions != source.engine.env.public_instructions
            or env.replay_specification() != source.engine.env.replay_specification()
            or env.execute().get('public_diagnostics') != source.engine.initial_public_diagnostics):
        raise ValueError('Fork does not expose the same original task snapshot')
    return CapabilityEpisode(engine, bundle, task_key=source.task_key, split=source.split,
        namespace=source.namespace, within=source.within, recursive=source.recursive)


def compare_reports(old, new, old_bundle, new_bundle):
    """A changed and actually executed role must produce additional task utility."""
    same = all(old.get(k) == new.get(k) for k in
               ('task_key', 'split', 'namespace', 'start_state_hash', 'limits', 'initial_quality'))
    if not same or old.get('executed_bundle') != old_bundle.hash or new.get('executed_bundle') != new_bundle.hash:
        raise ValueError('Unmatched source state, history, limits or bundle')
    for report in (old,new):
        if report['behavior_hash'] != digest(behavior(report['records'])):
            raise ValueError('Behavior hash differs from actual execution records')
        if any(type(report['cost'][key]) is not int or report['cost'][key] < 0
               or report['limits'][key] is None or report['cost'][key] > report['limits'][key]
               for key in report['cost']):
            raise ValueError('Measured branch cost exceeds its declared finite limits')
    changed_roles = [r for r in ROLES if ImprovementProgram(getattr(old_bundle, r)).function_hash('improve')
                     != ImprovementProgram(getattr(new_bundle, r)).function_hash('improve')]
    executed = []
    for role in changed_roles:
        method = ImprovementProgram(getattr(new_bundle, role))
        if any(r.get('stage') == 'capability_execution' and r.get('role') == role
               and r.get('program_hash') == method.hash and r.get('function_hash') == method.function_hash('improve')
               and not r.get('error') for r in new['records']):
            executed.append(role)
    oq, nq = old['quality'], new['quality']
    if oq['metric'] != nq['metric']:
        raise ValueError('Different feedback objectives')
    quality_gain = (nq['success'] and not oq['success']) or (
        type(nq['loss']) in (int, float) and type(oq['loss']) in (int, float)
        and nq['loss'] < oq['loss'] and not oq['success'])
    coupled = responses_coupled(old['records'], new['records'])
    changed = old['behavior_hash'] != new['behavior_hash']
    available = old.get('availability','complete') == new.get('availability','complete') == 'complete'
    accepted = bool(executed and changed and quality_gain and coupled and available)
    return {'task_key': old['task_key'], 'split': old['split'], 'namespace': old['namespace'],
            'old_bundle': old_bundle.hash, 'new_bundle': new_bundle.hash,
            'start_state_hash': old['start_state_hash'], 'limits': old['limits'],
            'changed_executed_roles': executed, 'behavior_changed': changed,
            'identical_request_responses_coupled': coupled,
            'availability':'complete' if available else 'unknown_request',
            'old_quality': oq, 'new_quality': nq, 'accepted': accepted,
            'old_report_hash': digest(old), 'new_report_hash': digest(new),
            'cost': {'old': old['cost'], 'new': new['cost']},
            'objective_scope': oq['metric'],
            'recursive_utility_demonstrated': False}


def responses_coupled(old, new):
    """Identical request occurrences cannot receive different samples as credit."""
    def tape(records):
        result = {}
        for row in records:
            if 'request' in row and not row.get('not_dispatched'):
                result.setdefault(digest(row['request']), []).append(
                    {'response': row.get('response'), 'error_type': row.get('error_type')})
        return result
    left, right = tape(old), tape(new)
    return all(a == b for key in left.keys() & right.keys()
               for a, b in zip(left[key], right[key]))


def compare_update_procedures(parent, candidate, generation_factory, task_factory,
                              observed_process, experience=()):
    """Generate actual next methods, freeze both, then execute at a common state.

    Factories restore real frozen checkpoints with prospective branch allowances.
    Identical model requests must use occurrence coupling. Generation and task
    execution costs are added; no candidate can inspect future state at generation.
    """
    if any(getattr(parent, r) != getattr(candidate, r) for r in ROLES):
        raise ValueError('A modifier ablation starts with the same task methods')
    if parent.modifier == candidate.modifier:
        raise ValueError('No successor learning procedure')
    old_generation, new_generation = generation_factory(parent), generation_factory(candidate)
    old_child, old_raw = old_generation.propose(observed_process, experience)
    new_child, new_raw = new_generation.propose(observed_process, experience)
    old_gen, new_gen = old_generation.report(), new_generation.report()
    for field in ('task_key', 'split', 'namespace', 'start_state_hash', 'limits', 'initial_quality'):
        if old_gen[field] != new_gen[field]:
            raise ValueError('Learning procedures received different support state/history/budget')
    # Both candidate outputs are fixed before either future factory is called.
    frozen = {'old_source': (old_child or parent).sources(),
              'new_source': (new_child or candidate).sources(),
              'old_revision_hash': digest(old_raw), 'new_revision_hash': digest(new_raw)}
    old_task, new_task = task_factory(old_child or parent), task_factory(new_child or candidate)
    old_task.run_round()
    new_task.run_round()
    old_result, new_result = old_task.report(), new_task.report()
    descendant = compare_reports(old_result, new_result, old_child or parent, new_child or candidate)
    learner = ImprovementProgram(candidate.modifier)
    learner_executed = any(row.get('stage') == 'capability_execution' and row.get('role') == 'modifier'
        and row.get('function') == 'improve' and row.get('program_hash') == learner.hash
        and row.get('function_hash') == learner.function_hash('improve') and not row.get('error')
        for row in new_gen['records'])
    coupled = responses_coupled(old_gen['records'], new_gen['records'])
    result = dict(descendant, old_bundle=parent.hash, new_bundle=candidate.hash,
        generated_methods_frozen_hash=digest(frozen), support_state_hash=old_gen['start_state_hash'],
        successor_modifier_executed=learner_executed, generated_new_method=new_child is not None,
        old_generation_report_hash=digest(old_gen), new_generation_report_hash=digest(new_gen),
        generation_responses_coupled=coupled, descendant_trial=copy.deepcopy(descendant))
    result['cost'] = {label: {k: gen['cost'][k] + task['cost'][k] for k in gen['cost']}
                      for label, gen, task in (('old', old_gen, old_result), ('new', new_gen, new_result))}
    result['limits'] = {k: (old_gen['limits'][k] + old_result['limits'][k]
                            if old_gen['limits'][k] is not None and old_result['limits'][k] is not None else None)
                        for k in old_gen['limits']}
    result['accepted'] = bool(descendant['accepted'] and learner_executed and new_child is not None and coupled)
    result['recursive_utility_demonstrated'] = result['accepted']
    result['scope'] = 'Conditional next-method utility; include candidate-learner generation cost separately in full stream accounting.'
    return result


class TwoScaleEvolution:
    """Explicit axes: local adaptation, procedural inheritance, and recursion."""
    def __init__(self, seed, memory=None, *, within=True, cross_task=True, recursive=True):
        if cross_task and memory is None:
            raise ValueError('Cross-task evolution requires a procedural store')
        self.seed, self.memory = seed, memory
        self.within, self.cross_task, self.recursive = within, cross_task, recursive

    def begin(self, engine, *, task_key, split, namespace, frozen_memory=None):
        if self.cross_task:
            if self.memory.namespace != namespace:
                raise ValueError('Use separate memory namespaces for separate dataset/domain streams')
            if split == 'test' and frozen_memory is None:
                raise ValueError('Freeze training memory before independent test evaluation')
            bundle = (self.memory.checkout_frozen(frozen_memory) if frozen_memory is not None
                      else self.memory.checkout())
        else:
            bundle = self.seed
        return CapabilityEpisode(engine, bundle, task_key=task_key, split=split, namespace=namespace,
                                 within=self.within, recursive=self.recursive)

    def retain_experience(self, episode, trial, summary):
        if not self.cross_task:
            return None
        return self.memory.record_trial(trial, producer_split=episode.split, method_summary=summary)

    def finish_training(self, episode):
        if self.cross_task:
            return self.memory.record_training_episode(episode.report())
        return None

    def declare_transfer(self, training_episode, candidate, validation_tasks, budget):
        if not self.cross_task or training_episode.split != 'train':
            raise ValueError('Cross-task transfer is proposed from training experience only')
        origin = training_episode.proposal_origin(candidate)
        if origin['initial_bundle'] != self.memory.checkout().hash:
            raise ValueError('Learning episode did not start from the current inherited version')
        return self.memory.declare_validation(candidate, parent_hash=origin['initial_bundle'],
            support_tasks=[training_episode.task_key], validation_tasks=validation_tasks,
            budget=budget, origin=origin)

    def propose_between_tasks(self, training_episode, observed_process, *, meta=False):
        if not self.cross_task:
            return None, {'deferred': True, 'reason': 'Cross-task evolution is disabled'}
        if training_episode.namespace != self.memory.namespace:
            raise ValueError('Wrong learning namespace')
        # Calls still use the episode engine's remaining paid allowance. A host
        # choosing a separate learning stage must explicitly budget that stage.
        return training_episode.propose(observed_process, self.memory.learning_view(),
                                        meta=meta, between_tasks=True)

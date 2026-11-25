"""Data-only capability evolution using the protected capability executor.

The model never returns executable source. A fixed compiler turns validated
policy data into bounded adapters so existing cost/utility audits still apply.
"""
import copy

from .capability_agent import CapabilityEpisode, clean_learning_input, fork_episode
from .core import digest
from .declarative_policy import DeclarativePolicy, editable_schema
from .procedural_memory import ProceduralMemory, atomic, read
from .program_runtime import ImprovementProgram


def event_packet(items, *, quality=None):
    """Bind observed feedback to stable references without inventing causes."""
    return clean_learning_input({'events': [
        {'record_hash': digest(item), 'observed_event': copy.deepcopy(item)}
        for item in items], 'observed_quality': quality})


class DeclarativeEpisode(CapabilityEpisode):
    def __init__(self, engine, policy, **kwargs):
        if not isinstance(policy, DeclarativePolicy):
            raise TypeError('Validated declarative policy required')
        self.policy = policy
        self.candidate_policies = {}
        super().__init__(engine, policy.compile(), **kwargs)

    def policy_for(self, bundle):
        if bundle.hash == self.bundle.hash:
            return self.policy
        candidate = self.candidate_policies[bundle.hash]
        if candidate.compile().hash != bundle.hash:
            raise ValueError('Policy/compiler identity differs')
        return candidate

    def learning_schema(self):
        return getattr(self.policy, 'editable_schema', editable_schema)()

    def propose(self, observed_process=None, experience=(), *, meta=False, between_tasks=False):
        if (not self.within and not between_tasks) or (meta and not self.recursive):
            return None, {'deferred': True, 'reason': 'This evolution axis is disabled'}
        if self.split == 'test':
            raise ValueError('Frozen test policies cannot learn from test outcomes')
        if between_tasks and self.split != 'train':
            raise ValueError('Between-task learning uses training experience only')
        if (not between_tasks and self.engine.phase == 'repair'
                and self.engine.incumbent['outcome'].get('success')):
            return None, {'deferred': True, 'reason': 'Verified successful repair already exists'}
        observed_process = self.process_feedback() if observed_process is None else observed_process
        schema = self.learning_schema()
        ctx = clean_learning_input({'phase': 'self', 'policy': self.policy.export(),
            'editable_schema': schema,
            'observed_process': observed_process, 'prior_method_experience': list(experience),
            'method_contract': 'Only update the supplied declarative policy fields. No source, code, tools, '
            'evaluation, evidence or budget edits. Role outputs and diagnoses are fallible claims. '
            'Each trial stores its ordered plan in trial.proposal.changes. Identical ordered repeats '
            'are already cached at zero new environment replays. Whole-plan failure does not show '
            'which component is ineffective. A textual change or a cheaper failure is not task utility. '
            'References must name supplied events.record_hash values. Reusable guidance must not '
            'contain task/entity identifiers, tool argument values or a case-specific repair answer.'})
        raw = self.execute('modifier', ctx, 'revise' if meta else 'improve')
        if raw.get('error'):
            return None, raw
        try:
            if raw.get('updates') and raw.get('target') not in schema:
                raise ValueError('The proposed target does not execute in this declared task phase')
            policy = self.policy.apply(raw, meta=meta)
            if policy is None:
                return None, raw
            references = {e['record_hash'] for e in observed_process.get('events', [])}
            if not set(raw.get('evidence_refs', ())).issubset(references):
                raise ValueError('Update cites an observation absent from its actual feedback')
            # Host identities must not be stored literally in reusable instructions.
            if self.task_key and self.task_key in str(raw.get('updates', {})):
                raise ValueError('Case-specific identity in reusable policy')
            candidate = policy.compile()
        except (ValueError, TypeError, KeyError) as exc:
            deferred = bool(getattr(exc, 'deferred', False))
            self.engine.records.append({'stage': 'capability_candidate_deferred' if deferred else 'capability_candidate_rejected',
                'parent_bundle': self.bundle.hash, 'raw_output_hash': digest(raw), 'error': str(exc)})
            if deferred:
                return None, dict(raw, deferred=True, reason=str(exc))
            return None, dict(raw, rejection=str(exc))
        self.candidate_policies[candidate.hash] = policy
        self.engine.records.append({'stage': 'capability_candidate_generated',
            'parent_bundle': self.bundle.hash, 'candidate_bundle': candidate.hash,
            'parent_policy': self.policy.policy_hash, 'candidate_policy': policy.policy_hash,
            'learning_procedure_hash': ImprovementProgram(self.bundle.modifier).hash,
            'learning_function': 'revise' if meta else 'improve', 'meta': meta,
            'raw_output_hash': digest(raw), 'between_tasks': between_tasks,
            'evolution_representation': 'validated_declarative_data'})
        return candidate, raw

    def install(self, candidate, trial, **kwargs):
        policy = self.policy_for(candidate)
        result = super().install(candidate, trial, **kwargs)
        if self.bundle.hash == candidate.hash:
            self.policy = policy
        return result

    def report(self):
        result = super().report()
        compiled = self.policy.compile()
        if compiled.hash != self.bundle.hash:
            raise ValueError('Executed adapter differs from the active policy declaration')
        result.update(policy_hash=self.policy.policy_hash,
                      policy_compiled_bundle_hash=compiled.hash,
                      evolution_representation='validated_declarative_data')
        return result


def fork_declarative(source, policy, provider, *, limits, env=None):
    temporary = fork_episode(source, policy.compile(), provider, limits=limits, env=env)
    episode_type = DeclarativeEpisode
    if policy.export().get('version') == 5:
        from .three_capabilities import ThreeCapabilityEpisode
        episode_type = ThreeCapabilityEpisode
    return episode_type(temporary.engine, policy, task_key=source.task_key,
        split=source.split, namespace=source.namespace, within=source.within, recursive=source.recursive)


class DeclarativeMemory:
    """Bind existing audited procedural inheritance to its editable data object."""
    def __init__(self, folder, namespace, *, writable=True):
        self.store = ProceduralMemory(folder, namespace, writable=writable)

    def retain_policy(self, policy):
        if not self.store.writable:
            raise ValueError('Read-only policy memory')
        bundle = policy.compile()
        path = self.store.root / 'policy_objects' / (bundle.hash + '.json')
        value = {'policy': policy.export(), 'policy_hash': policy.policy_hash,
                 'compiled_bundle_hash': bundle.hash}
        if path.exists() and read(path) != value:
            raise ValueError('Stored policy identity differs')
        atomic(path, value)
        return bundle

    def initialize(self, policy):
        bundle = self.retain_policy(policy)
        self.store.initialize(bundle)

    def checkout(self, frozen=None):
        bundle = self.store.checkout() if frozen is None else self.store.checkout_frozen(frozen)
        value = read(self.store.root / 'policy_objects' / (bundle.hash + '.json'))
        if value['policy'].get('version') == 5:
            from .three_capabilities import ThreeCapabilityPolicy
            policy = ThreeCapabilityPolicy.from_dict(value['policy'])
        elif value['policy'].get('version') == 4:
            from .strong_ledger_policy import StrongLedgerPolicy
            policy = StrongLedgerPolicy.from_dict(value['policy'])
        elif value['policy'].get('version') == 3:
            from .correctable_policy import CorrectablePolicy
            policy = CorrectablePolicy.from_dict(value['policy'])
        elif value['policy'].get('version') == 2:
            from .accumulating_policy import AccumulatingPolicy
            policy = AccumulatingPolicy.from_dict(value['policy'])
        else:
            policy = DeclarativePolicy.from_dict(value['policy'])
        if (policy.policy_hash != value['policy_hash'] or policy.compile().hash != bundle.hash
                or value['compiled_bundle_hash'] != bundle.hash):
            raise ValueError('Inherited policy/compiler identity mismatch')
        return policy


class DeclarativeEvolution:
    """Both local adaptation and prospective cross-task policy inheritance.

    Validation/promotion use the existing executed-evidence rules. A research
    candidate may be retained without replacing the active, validated policy.
    """
    def __init__(self, seed, memory=None, *, within=True, cross_task=True, recursive=True):
        if not isinstance(seed, DeclarativePolicy):
            raise TypeError('A declarative seed is required')
        if cross_task and memory is None:
            raise ValueError('Cross-task evolution requires a policy memory')
        self.seed, self.memory = seed, memory
        self.within, self.cross_task, self.recursive = within, cross_task, recursive

    def begin(self, engine, *, task_key, split, namespace, frozen_memory=None):
        if self.cross_task:
            if self.memory.store.namespace != namespace:
                raise ValueError('Separate memory namespaces for separate dataset streams')
            if split == 'test' and frozen_memory is None:
                raise ValueError('Freeze memory before independent test evaluation')
            policy = self.memory.checkout(frozen_memory)
        else:
            policy = self.seed
        episode_type = DeclarativeEpisode
        if policy.export().get('version') == 5:
            from .three_capabilities import ThreeCapabilityEpisode
            episode_type = ThreeCapabilityEpisode
        return episode_type(engine, policy, task_key=task_key, split=split,
            namespace=namespace, within=self.within, recursive=self.recursive)

    def retain_experience(self, episode, trial, summary):
        if self.cross_task:
            return self.memory.store.record_trial(trial, producer_split=episode.split, method_summary=summary)
        return None

    def finish_training(self, episode):
        if self.cross_task:
            return self.memory.store.record_training_episode(episode.report())
        return None

    def propose_between_tasks(self, training_episode, observed_process=None, *, meta=False):
        if not self.cross_task:
            return None, {'deferred': True, 'reason': 'Cross-task evolution is disabled'}
        if training_episode.namespace != self.memory.store.namespace:
            raise ValueError('Wrong learning memory namespace')
        candidate, raw = training_episode.propose(observed_process,
            self.memory.store.learning_view(), meta=meta, between_tasks=True)
        if candidate is not None:
            self.memory.retain_policy(training_episode.policy_for(candidate))
        return candidate, raw

    def declare_transfer(self, training_episode, candidate, validation_tasks, budget):
        if not self.cross_task or training_episode.split != 'train':
            raise ValueError('Transfer must originate from training')
        origin = training_episode.proposal_origin(candidate)
        if origin['initial_bundle'] != self.memory.checkout().compile().hash:
            raise ValueError('Learning did not start at the current inherited policy')
        self.memory.retain_policy(training_episode.policy_for(candidate))
        return self.memory.store.declare_validation(candidate,
            parent_hash=origin['initial_bundle'], support_tasks=[training_episode.task_key],
            validation_tasks=validation_tasks, budget=budget, origin=origin)

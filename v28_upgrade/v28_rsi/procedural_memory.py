"""Content-addressed procedural inheritance; test episodes cannot teach the store.

The store retains executable versions and failed method trials, not task answers.
Promotion needs a prospectively declared development-validation set. It does not
certify benchmark correctness, method generality, or recursive utility by itself.
"""
import copy
import json
from pathlib import Path

from .capability_agent import CapabilityBundle, clean_learning_input
from .core import digest
from .program_runtime import ImprovementProgram


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class ProceduralMemory:
    """One writer per experiment; a lock rejects accidental concurrent writers."""
    def __init__(self, folder, namespace, *, writable=True):
        if not namespace or not isinstance(namespace, str):
            raise ValueError('Declare a dataset/domain namespace')
        self.root, self.namespace, self.writable = Path(folder), namespace, writable
        if (self.root / 'index.json').exists():
            index = read(self.root / 'index.json')
            if index['namespace'] != namespace:
                raise ValueError('Cross-domain inheritance requires an explicit separate protocol')

    def initialize(self, bundle):
        if not self.writable:
            raise ValueError('Read-only procedural memory')
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock():
            if (self.root / 'index.json').exists():
                raise ValueError('Existing procedural memory is never reset')
            self._object('bundles', bundle.sources())
            atomic(self.root / 'index.json', {'namespace': self.namespace, 'active': bundle.hash,
                'generation': 0, 'experiences': [], 'promotions': [],
                'scope': 'Procedural method inheritance; empirical utility requires actual held-aside validation.'})

    def _object(self, kind, value):
        key = digest(value)
        path = self.root / kind / (key + '.json')
        if path.exists():
            if digest(read(path)) != key:
                raise ValueError('Corrupt content-addressed object')
        else:
            atomic(path, value)
        return key

    def _load(self, kind, key):
        if not isinstance(key, str) or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('Invalid object hash')
        value = read(self.root / kind / (key + '.json'))
        if digest(value) != key:
            raise ValueError('Procedural memory object hash mismatch')
        return value

    def checkout(self):
        index = read(self.root / 'index.json')
        return CapabilityBundle(**self._load('bundles', index['active']))

    def freeze(self):
        index = read(self.root / 'index.json')
        bundle = self.checkout()
        return {'namespace': self.namespace, 'generation': index['generation'],
                'bundle_hash': bundle.hash, 'index_hash': digest(index),
                'experience_hashes': list(index['experiences'])}

    def checkout_frozen(self, frozen):
        if frozen['namespace'] != self.namespace:
            raise ValueError('Wrong frozen memory namespace')
        return CapabilityBundle(**self._load('bundles', frozen['bundle_hash']))

    def record_trial(self, trial, *, producer_split, method_summary):
        """Negative trials are retained too; no raw case, trace or repair answers."""
        if not self.writable or producer_split not in {'train', 'development_validation'}:
            raise ValueError('Test outcomes cannot update learning memory')
        if trial.get('namespace') != self.namespace or trial.get('split') != producer_split:
            raise ValueError('Wrong trial split or namespace')
        allowed = {'failure_pattern', 'method_change', 'applicability', 'limitations'}
        if set(method_summary) != allowed or any(not isinstance(v, str) or len(v) > 800
                                                for v in method_summary.values()):
            raise ValueError('Bounded abstract method summary required')
        clean_learning_input(method_summary)
        # Host-only trial identity is saved for split checks, never exported to a model.
        value = {'trial': copy.deepcopy(trial), 'summary': copy.deepcopy(method_summary)}
        with self._lock():
            key = self._object('experiences', value)
            index = read(self.root / 'index.json')
            if key not in index['experiences']:
                index['experiences'].append(key)
                atomic(self.root / 'index.json', index)
        return key

    def learning_view(self, *, frozen=None, maximum=4):
        if not 0 <= maximum <= 8:
            raise ValueError('Bounded method experience retrieval')
        if frozen is not None and frozen['namespace'] != self.namespace:
            raise ValueError('Wrong frozen experience namespace')
        keys = (frozen['experience_hashes'] if frozen is not None
                else read(self.root / 'index.json')['experiences'])
        result = []
        for key in (keys[-maximum:] if maximum else []):
            item = self._load('experiences', key)
            trial = item['trial']
            result.append({'summary': item['summary'],
                'method_trial': {'changed_executed_roles': trial.get('changed_executed_roles', []),
                    'behavior_changed': trial.get('behavior_changed', False),
                    'accepted': trial.get('accepted', False),
                    'old_quality': trial.get('old_quality'), 'new_quality': trial.get('new_quality'),
                    'objective_scope': trial.get('objective_scope')}})
        return clean_learning_input(result)

    def declare_validation(self, candidate, *, parent_hash, support_tasks, validation_tasks,
                           budget, minimum_tasks=2, origin=None):
        if not self.writable:
            raise ValueError('Read-only procedural memory')
        support, validation = set(support_tasks), list(validation_tasks)
        if (not support or len(validation) < minimum_tasks or len(set(validation)) != len(validation)
                or support.intersection(validation) or minimum_tasks < 2):
            raise ValueError('Distinct prospective validation tasks, separate from support, are required')
        if set(validation).intersection(self.observed_tasks()):
            raise ValueError('Validation tasks already contributed to inherited learning experience')
        if self.checkout().hash != parent_hash or candidate.hash == parent_hash:
            raise ValueError('Candidate must descend from the current active methods')
        required = {'model_calls', 'replays', 'queries', 'tokens'}
        if set(budget) != required or any(type(v) is not int or v < 0 for v in budget.values()):
            raise ValueError('Freeze all validation resource ceilings')
        plan = {'namespace': self.namespace, 'parent_hash': parent_hash, 'candidate_hash': candidate.hash,
                'support_tasks': sorted(support), 'validation_tasks': validation,
                'budget': copy.deepcopy(budget), 'minimum_tasks': minimum_tasks,
                'origin': copy.deepcopy(origin) if origin is not None else {'kind': 'unverified_or_manual_control'}}
        if origin is not None and (origin.get('kind') != 'executed_learning_procedure'
                or origin.get('split') != 'train' or origin.get('namespace') != self.namespace
                or origin.get('candidate_bundle') != candidate.hash
                or origin.get('initial_bundle') != parent_hash or origin.get('task_key') not in support):
            raise ValueError('Invalid learned candidate provenance')
        with self._lock():
            self._object('bundles', candidate.sources())
            key = self._object('validation_plans', plan)
        return key

    def observed_tasks(self):
        index = read(self.root / 'index.json')
        tasks = {self._load('experiences', key)['trial']['task_key'] for key in index['experiences']}
        for key in index['promotions']:
            promotion = self._load('promotions', key)
            plan = self._load('validation_plans', promotion['plan'])
            tasks.update(plan['support_tasks'])
            tasks.update(plan['validation_tasks'])
        for key in index.get('validations', []):
            outcome = self._load('validations', key)
            plan = self._load('validation_plans', outcome['plan'])
            tasks.update(plan['support_tasks'])
            tasks.update(plan['validation_tasks'])
        tasks.update(self._load('training_costs', key)['task_key'] for key in index.get('training_costs', []))
        return tasks

    def record_training_episode(self, report):
        if not self.writable or report.get('split') != 'train' or report.get('namespace') != self.namespace:
            raise ValueError('Only declared training episodes enter the learning cost ledger')
        value = {key: copy.deepcopy(report[key]) for key in
            ('task_key','split','namespace','initial_bundle','executed_bundle','start_state_hash','cost')}
        value['episode_report_hash'] = digest(report)
        with self._lock():
            index = read(self.root / 'index.json')
            keys = index.setdefault('training_costs', [])
            previous = next((self._load('training_costs', key) for key in keys
                             if self._load('training_costs', key)['task_key'] == value['task_key']), None)
            if previous is not None:
                if previous != value:
                    raise ValueError('A sealed training episode cannot be overwritten or counted twice')
                return digest(value)
            key = self._object('training_costs', value)
            keys.append(key)
            atomic(self.root / 'index.json', index)
        return key

    def cost_ledger(self):
        index = read(self.root / 'index.json')
        fields = ('model_calls','tokens','replays','queries')
        training = [self._load('training_costs', key)['cost'] for key in index.get('training_costs', [])]
        validation = [trial['cost'][branch] for key in index.get('validations', [])
                      for trial in self._load('validations', key)['trials'] for branch in ('old','new')]
        def total(values):
            return {key:sum(row[key] for row in values) for key in fields}
        return {'training_episodes':total(training), 'cross_task_validation':total(validation),
                'total_learning':total([*training,*validation]),
                'scope':'Logical learning cost. Training episodes include their debited within-task probes. Cross-task validation includes failed promotions. Actual HTTP journals, UNKNOWN reservations and referenced baseline preparation costs remain separate mandatory accounting.'}

    def promote(self, plan_hash, trials):
        return self._promote(plan_hash, trials, modifier=False)

    def promote_modifier(self, plan_hash, trials):
        return self._promote(plan_hash, trials, modifier=True)

    def _promote(self, plan_hash, trials, *, modifier):
        if not self.writable:
            raise ValueError('Read-only procedural memory')
        plan = self._load('validation_plans', plan_hash)
        keyed = {trial['task_key']: trial for trial in trials}
        if len(keyed) != len(trials) or set(keyed) != set(plan['validation_tasks']):
            raise ValueError('Every prospectively frozen validation case must be retained')
        # Save complete validly identified outcomes BEFORE any quality rejection,
        # so paid unsuccessful validation cannot disappear from learning cost.
        for trial in trials:
            if (trial.get('split') != 'development_validation' or trial.get('namespace') != self.namespace
                    or trial.get('old_bundle') != plan['parent_hash'] or trial.get('new_bundle') != plan['candidate_hash']
                    or trial.get('limits') != plan['budget']):
                raise ValueError('Validation identity, split or budget mismatch')
            if any(type(value) is not int or value < 0 for branch in ('old','new')
                   for value in trial['cost'][branch].values()):
                raise ValueError('Invalid measured validation cost')
        with self._lock():
            index = read(self.root / 'index.json')
            outcome = {'plan':plan_hash,'trials':copy.deepcopy(trials)}
            old = next((self._load('validations', key) for key in index.get('validations', [])
                        if self._load('validations', key)['plan'] == plan_hash), None)
            if old is not None and old != outcome:
                raise ValueError('A frozen validation outcome cannot be replaced')
            key = self._object('validations', outcome)
            if key not in index.setdefault('validations', []):
                index['validations'].append(key)
                atomic(self.root / 'index.json', index)
        accepted = []
        for key in plan['validation_tasks']:
            trial = keyed[key]
            if trial.get('availability','complete') != 'complete':
                raise ValueError('Unresolved validation request; retain previous methods')
            if (trial.get('split') != 'development_validation' or trial.get('namespace') != self.namespace
                    or trial.get('old_bundle') != plan['parent_hash'] or trial.get('new_bundle') != plan['candidate_hash']
                    or trial.get('limits') != plan['budget']):
                raise ValueError('Validation identity, split or budget mismatch')
            for branch in ('old', 'new'):
                cost = trial['cost'][branch]
                if any(cost[k] > plan['budget'][k] or cost[k] < 0 for k in plan['budget']):
                    raise ValueError('Validation cost exceeded frozen ceilings')
            old, new = trial['old_quality'], trial['new_quality']
            if old['metric'] != new['metric']:
                raise ValueError('Mismatched validation objectives')
            # Conservative initial promotion: all validation cases must be usable,
            # none regress, and at least one has executed, distinguishable utility.
            if ((old['success'] and not new['success']) or old['loss'] is None or new['loss'] is None
                    or (not new['success'] and new['loss'] > old['loss'])):
                raise ValueError('Validation regression or unresolved result; retain previous methods')
            accepted.append(bool(trial.get('accepted')))
        if not any(accepted):
            raise ValueError('No executed method utility beyond the fixed parent')
        parent_modifier = ImprovementProgram(self._load('bundles', plan['parent_hash'])['modifier'])
        child_modifier = ImprovementProgram(self._load('bundles', plan['candidate_hash'])['modifier'])
        # Declaration provenance may change when task lessons accumulate. Only
        # an actual updater function change is a learning-procedure update.
        modifier_changed = any(parent_modifier.function_hash(function) != child_modifier.function_hash(function)
                               for function in ('improve', 'revise'))
        if modifier_changed != modifier:
            raise ValueError('Task-method and learning-procedure validations are separate')
        if modifier and any(not (trial.get('recursive_utility_demonstrated')
                                and trial.get('successor_modifier_executed')
                                and trial.get('generated_new_method')
                                and trial.get('generation_responses_coupled')
                                and trial.get('descendant_trial', {}).get('accepted'))
                            for trial in trials if trial.get('accepted')):
            raise ValueError('No executed successor-to-next-method utility chain')
        with self._lock():
            index = read(self.root / 'index.json')
            if index['active'] != plan['parent_hash']:
                raise ValueError('Active methods changed during frozen validation')
            proof = {'plan': plan_hash, 'trials': copy.deepcopy(trials), 'generation': index['generation'] + 1}
            proof_hash = self._object('promotions', proof)
            index.update(active=plan['candidate_hash'], generation=proof['generation'])
            index['promotions'].append(proof_hash)
            atomic(self.root / 'index.json', index)
        return proof_hash

    def _lock(self):
        store = self
        class Lock:
            def __enter__(self):
                if not store.writable:
                    raise ValueError('Read-only procedural memory')
                store.root.mkdir(parents=True, exist_ok=True)
                self.path = store.root / 'writer.lock'
                self.handle = self.path.open('x', encoding='utf-8')
                return self

            def __exit__(self, *_):
                self.handle.close()
                self.path.unlink()
        return Lock()

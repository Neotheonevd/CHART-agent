"""Synthetic mechanics tests, NOT experiments or evidence that RSI improves scores."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from v28_rsi.capability_agent import (CapabilityBundle, CapabilityEpisode, TwoScaleEvolution,
    clean_learning_input, compare_reports, compare_update_procedures, responses_coupled)
from v28_rsi.capability_agent import fork_episode
from v28_rsi.capability_agent import behavior
from v28_rsi.capability_seeds import method
from v28_rsi.core import digest
from v28_rsi.procedural_memory import ProceduralMemory
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


HERE = Path(__file__).resolve().parents[1]
BASE_READER = method('    return {"readings":ctx.get("empty_readings",[])}\n')
NEW_READER = method('    return {"readings":[api.diagnose({"requestor":"user","name":"inspect","arguments":{}})]}\n')
RELATIONS = method('    return {"hypotheses":ctx["role_results"].get("reader",{})}\n')
JUDGER = method('    return {"comparison":ctx["role_results"].get("relations",{})}\n')
REPAIRER = method('''    observations = ctx["role_results"].get("reader",{}).get("readings",[])
    return {"changes":[{"requestor":"user","name":"fixture_action","arguments":{}}] if observations else []}
''')
OLD_MODIFIER = '''def improve(ctx, api):
    return api.ask("fixture fixed learner", {"methods":ctx["methods"],"process":ctx["observed_process"]})

def revise(ctx, api):
    return api.ask("fixture self revision", {"observed_process":ctx["observed_process"]})
'''
NEW_MODIFIER = OLD_MODIFIER.replace('fixture fixed learner', 'fixture successor learner')


def bundle():
    return CapabilityBundle(BASE_READER, RELATIONS, JUDGER, REPAIRER, OLD_MODIFIER)


class Environment:
    public_instructions = {'goal': 'Engineering fixture goal; no benchmark task used'}

    def replay_specification(self):
        return {'max_changes': 1, 'tools': [{'name': 'fixture_action', 'requestor': 'user', 'parameters': {}}],
                'read_only_tools': [{'name': 'inspect', 'requestor': 'user', 'parameters': {}}]}

    def execute(self, changes=()):
        changes = list(changes or [])
        success = bool(changes and changes[0]['name'] == 'fixture_action')
        return {'success': success, 'absolute_error': int(not success), 'errors': [],
                'interventions_executed': copy.deepcopy(changes),
                'tool_results': [{'mutating': True} for _ in changes],
                'public_diagnostics': {'state': 'done' if success else 'initial'}}

    def diagnose(self, name, arguments, requestor):
        assert name == 'inspect'
        return {'fixture_observation': 'One real diagnostic call occurred'}


class Provider:
    def __init__(self, tokens=10000):
        self.calls = self.used_tokens = 0
        self.requests = []
        self.config = SimpleNamespace(max_total_tokens=tokens)

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 100
        self.requests.append(copy.deepcopy(request))
        system = request['messages'][0]['content']
        if system.startswith('fixture fixed learner'):
            return {'source': None, 'reason': 'Engineering no-change control'}
        if system.startswith('fixture successor learner'):
            return {'role': 'reader', 'source': NEW_READER, 'defect': 'Engineering scope fixture'}
        if system.startswith('fixture self revision'):
            return {'source': NEW_MODIFIER, 'defect': 'Engineering recursive execution fixture'}
        raise AssertionError('Unexpected live/model request in offline tests')


def episode(b, key='unit-task', split='train', within=True, recursive=True):
    engine = ProgramAgent(Provider(), phase='repair', env=Environment(),
                          max_calls=2, max_replays=4, max_queries=2)
    return CapabilityEpisode(engine, b, task_key=key, split=split, namespace='unit-only',
                             within=within, recursive=recursive)


def actual_pair(old, new, key='unit-task', split='train'):
    before, after = episode(old, key, split), episode(new, key, split)
    before.run_round()
    after.run_round()
    return compare_reports(before.report(), after.report(), old, new), before, after


def test_each_role_really_executes_and_changed_reader_changes_later_repair():
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    trial, before, after = actual_pair(old, new)
    assert not before.engine.incumbent['outcome']['success']
    assert after.engine.incumbent['outcome']['success']
    assert trial['accepted'] and trial['changed_executed_roles'] == ['reader']
    assert after.report()['cost']['queries'] == 1
    assert [r['role'] for r in after.report()['records'] if r['stage'] == 'capability_execution'] == [
        'reader', 'relations', 'judger', 'repairer']


def test_local_install_requires_actual_same_task_validated_successor():
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    trial, _, _ = actual_pair(old, new)
    current = episode(old)
    _, old_execution, new_execution = actual_pair(old, new)
    current.install(new, trial, evaluated_episodes=(old_execution,new_execution))
    assert current.run_round()['outcome']['success']
    assert current.bundle.hash == new.hash
    with pytest.raises(ValueError):
        episode(old, key='other-task').install(new, trial)
    with pytest.raises(ValueError):
        episode(old, within=False).install(new, trial)


def test_local_pair_is_charged_and_real_success_retained_inside_parent_budget():
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    current = episode(old)
    def factory(source, b, limits, label):
        provider = Provider(tokens=source.engine.logical_tokens + limits['tokens'])
        return fork_episode(source, b, provider, limits=limits, env=Environment())
    trial = current.test_candidate(new, factory)
    assert trial['accepted'] and current.bundle.hash == new.hash
    assert current.engine.replays == 2 and current.engine.diagnostic_queries == 1
    assert current.engine.incumbent['outcome']['success']
    assert current.report()['cost']['replays'] == 2


def test_fork_rejects_unbounded_provider_and_reused_environment_before_dispatch():
    current = episode(bundle())
    limits = {k:v//2 for k,v in current.remaining().items()}
    with pytest.raises(ValueError):
        fork_episode(current, bundle(), Provider(), limits=limits, env=Environment())
    with pytest.raises(ValueError):
        fork_episode(current, bundle(), Provider(tokens=5000), limits=limits, env=current.engine.env)


def test_noop_scope_and_source_only_changes_receive_no_credit():
    old = bundle()
    with pytest.raises(ValueError):
        old.edit_role('reader', BASE_READER + '\n# cosmetic\n')
    with pytest.raises(ValueError):
        old.edit_role('reader', NEW_READER.replace('return {"source":None}', 'return {"source":"different"}'))
    changed_modifier = old.edit_modifier(NEW_MODIFIER)
    trial, _, _ = actual_pair(old, changed_modifier)
    assert not trial['accepted'] and not trial['changed_executed_roles']


def test_actual_success_is_retained_when_later_method_throws():
    old = bundle().edit_role('reader', NEW_READER)
    current = episode(old)
    current.run_round()
    current.bundle = old.edit_role('reader', method('    return ctx["missing_key"]\n'))
    assert current.run_round()['outcome']['success']
    assert current.report()['quality']['success']


def test_learning_procedure_successor_is_actually_used_to_generate_next_skill():
    old = bundle()
    learning = episode(old)
    successor, raw = learning.propose([{'event': 'Engineering observed method failure'}], meta=True)
    assert successor.modifier == NEW_MODIFIER
    assert all(getattr(old, role) == getattr(successor, role) for role in ('reader','relations','judger','repairer'))
    trial = compare_update_procedures(old, successor,
        lambda b: episode(b, 'support'), lambda b: episode(b, 'later-task', 'development_validation'),
        [{'event': 'Engineering observed method failure'}])
    assert trial['accepted'] and trial['recursive_utility_demonstrated']
    assert trial['successor_modifier_executed'] and trial['generated_new_method']
    assert trial['cost']['new']['model_calls'] == 1
    assert trial['limits']['model_calls'] == 4
    assert trial['new_quality']['success'] and not trial['old_quality']['success']


def test_recursion_can_be_disabled_and_cannot_change_world_apis():
    current = episode(bundle(), recursive=False)
    candidate, result = current.propose([], meta=True)
    assert candidate is None and result['deferred'] and current.engine.calls == 0
    bad = bundle().edit_modifier(OLD_MODIFIER.replace(
        'return api.ask("fixture fixed learner", {"methods":ctx["methods"],"process":ctx["observed_process"]})',
        'return api.evaluate({"changes":[]})'))
    candidate, result = episode(bad).propose([])
    assert candidate is None and result['error']['type'] == 'ProgramError'


def test_same_request_different_sampling_cannot_be_claimed_as_method_gain():
    req = {'messages': [{'role': 'user', 'content': 'same'}]}
    assert not responses_coupled([{'request':req,'response':{'x':1}}], [{'request':req,'response':{'x':2}}])
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    trial, before, after = actual_pair(old, new)
    a, b = before.report(), after.report()
    a['records'].append({'request':req, 'response':{'x':1}})
    b['records'].append({'request':req, 'response':{'x':2}})
    a['behavior_hash'] = digest(behavior(a['records']))
    b['behavior_hash'] = digest(behavior(b['records']))
    assert not compare_reports(a, b, old, new)['accepted']


def test_extra_budget_or_wrong_actual_function_cannot_pass():
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    _, before, after = actual_pair(old, new)
    a, b = before.report(), after.report()
    b['limits']['model_calls'] += 1
    with pytest.raises(ValueError):
        compare_reports(a, b, old, new)
    b = after.report()
    for row in b['records']:
        if row.get('role') == 'reader':
            row['function_hash'] = 'wrong'
    assert not compare_reports(a, b, old, new)['accepted']


@pytest.fixture
def memory():
    root = HERE / 'studies'
    with tempfile.TemporaryDirectory(prefix='unit_two_scale_', dir=root) as folder:
        assert Path(folder).resolve().is_relative_to(root.resolve())
        store = ProceduralMemory(Path(folder) / 'memory', 'unit-only')
        store.initialize(bundle())
        yield store


SUMMARY = {'failure_pattern':'Engineering empty evidence route', 'method_change':'Acquire a documented observation',
           'applicability':'Synthetic mechanics only', 'limitations':'No empirical RSI result'}


def promoted_role(memory):
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    plan = memory.declare_validation(new, parent_hash=old.hash, support_tasks=['support'],
        validation_tasks=['val-a','val-b'], budget=episode(old).limits)
    trials = [actual_pair(old, new, key, 'development_validation')[0] for key in ('val-a','val-b')]
    memory.promote(plan, trials)
    return old, new, trials


def test_cross_task_inherits_executable_method_and_local_only_resets(memory):
    old, new, _ = promoted_role(memory)
    stream = TwoScaleEvolution(old, memory, within=False, cross_task=True)
    engine = episode(old, 'next').engine
    later = stream.begin(engine, task_key='next', split='train', namespace='unit-only')
    assert later.bundle.hash == new.hash and later.run_round()['outcome']['success']
    local_only = TwoScaleEvolution(old, within=True, cross_task=False)
    reset = local_only.begin(episode(old).engine, task_key='next', split='train', namespace='unit-only')
    assert reset.bundle.hash == old.hash and not reset.run_round()['outcome']['success']


def test_frozen_test_memory_does_not_receive_later_training_updates(memory):
    frozen = memory.freeze()
    old, new, _ = promoted_role(memory)
    stream = TwoScaleEvolution(old, memory)
    with pytest.raises(ValueError):
        stream.begin(episode(old).engine, task_key='test', split='test', namespace='unit-only')
    test = stream.begin(episode(old).engine, task_key='test', split='test', namespace='unit-only', frozen_memory=frozen)
    assert test.bundle.hash == old.hash
    assert memory.checkout().hash == new.hash


def test_negative_experience_is_retained_but_test_cannot_teach(memory):
    old = bundle()
    negative = actual_pair(old, old, 'failed-learning')[0]
    key = memory.record_trial(negative, producer_split='train', method_summary=SUMMARY)
    view = memory.learning_view()
    assert view[0]['method_trial']['accepted'] is False
    assert 'failed-learning' not in json.dumps(view)
    assert 'task_key' not in json.dumps(view) and 'proposal' not in json.dumps(view)
    with pytest.raises(ValueError):
        memory.record_trial(dict(negative, split='test'), producer_split='test', method_summary=SUMMARY)
    assert memory.freeze()['experience_hashes'] == [key]


def test_validation_is_prospective_complete_and_disjoint(memory):
    old, new = bundle(), bundle().edit_role('reader', NEW_READER)
    with pytest.raises(ValueError):
        memory.declare_validation(new, parent_hash=old.hash, support_tasks=['a'], validation_tasks=['a','b'], budget=episode(old).limits)
    plan = memory.declare_validation(new, parent_hash=old.hash, support_tasks=['support'],
        validation_tasks=['a','b'], budget=episode(old).limits)
    trial = actual_pair(old, new, 'a', 'development_validation')[0]
    with pytest.raises(ValueError):
        memory.promote(plan, [trial])
    with pytest.raises(ValueError):
        memory.promote(plan, [trial, dict(trial, task_key='b', split='test')])
    assert memory.checkout().hash == old.hash


def test_persistent_modifier_requires_next_method_utility(memory):
    old, new = bundle(), bundle().edit_modifier(NEW_MODIFIER)
    trials = [compare_update_procedures(old, new, lambda b: episode(b, 'support'),
        lambda b, key=key: episode(b, key, 'development_validation'), []) for key in ('a','b')]
    plan = memory.declare_validation(new, parent_hash=old.hash, support_tasks=['support'],
        validation_tasks=['a','b'], budget=trials[0]['limits'])
    with pytest.raises(ValueError):
        memory.promote(plan, trials)
    memory.promote_modifier(plan, trials)
    assert memory.checkout().modifier == NEW_MODIFIER
    # A later training episode truly executes the inherited modifier.
    later = episode(memory.checkout(), 'next')
    child, _ = later.propose([])
    assert child.reader == NEW_READER


def test_host_identity_and_gold_are_rejected_before_any_learning_call():
    current = episode(bundle())
    for bad in ({'task_id':'secret'}, {'nested':{'mistake_step':3}}, {'hidden_assertions':[]}):
        with pytest.raises(ValueError):
            current.propose([bad])
    assert current.engine.calls == 0


def test_between_task_learning_works_without_within_task_updates(memory):
    stream = TwoScaleEvolution(bundle(), memory, within=False)
    current = stream.begin(episode(bundle()).engine, task_key='training', split='train', namespace='unit-only')
    assert current.propose([])[0] is None
    child, _ = stream.propose_between_tasks(current, [], meta=True)
    assert child.modifier == NEW_MODIFIER and current.engine.calls == 1
    test = episode(bundle(), split='test', within=False)
    with pytest.raises(ValueError):
        stream.propose_between_tasks(test, [], meta=True)


def test_content_integrity_namespace_and_readonly_enforced(memory):
    frozen = memory.freeze()
    with pytest.raises(ValueError):
        ProceduralMemory(memory.root, 'other-domain')
    readonly = ProceduralMemory(memory.root, 'unit-only', writable=False)
    assert readonly.checkout().hash == bundle().hash
    with pytest.raises(ValueError):
        readonly.record_trial({}, producer_split='train', method_summary=SUMMARY)
    path = memory.root / 'bundles' / (frozen['bundle_hash'] + '.json')
    path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError):
        memory.checkout_frozen(frozen)


def test_recursive_local_validation_charges_generation_and_retains_actual_solution():
    current = episode(bundle())
    current.engine.max_calls = 12
    current = CapabilityEpisode(current.engine, bundle(), task_key='unit-task', split='train', namespace='unit-only')
    candidate, _ = current.propose([{'event':'Engineering modifier failure'}], meta=True)
    def factory(source, b, limits, label):
        return fork_episode(source, b, Provider(source.engine.logical_tokens + limits['tokens']),
                            limits=limits, env=Environment())
    trial = current.test_modifier(candidate, factory)
    assert trial['recursive_utility_demonstrated']
    assert current.bundle.modifier == NEW_MODIFIER
    assert current.engine.calls == 3  # self-revision plus TWO actual learner calls
    assert current.engine.replays == 2 and current.engine.incumbent['outcome']['success']


def test_learned_transfer_provenance_and_previous_validation_are_tracked(memory):
    stream = TwoScaleEvolution(bundle(), memory)
    learning = episode(bundle().edit_modifier(NEW_MODIFIER), 'support')
    # Make the current inherited learner match the actual initialized store.
    candidate, _ = learning.propose([])
    with pytest.raises(ValueError):
        stream.declare_transfer(learning, candidate, ['a','b'], episode(bundle()).limits)
    origin = learning.proposal_origin(candidate)
    assert origin['kind'] == 'executed_learning_procedure' and origin['task_key'] == 'support'
    old, new, _ = promoted_role(memory)
    assert {'support','val-a','val-b'} <= memory.observed_tasks()
    another = new.edit_role('relations', method('    return {"updated":ctx.get("phase")}\n'))
    with pytest.raises(ValueError):
        memory.declare_validation(another, parent_hash=new.hash, support_tasks=['next'],
                                 validation_tasks=['val-a','fresh'], budget=episode(new).limits)


def test_actual_feedback_is_available_without_handwritten_failure_and_bad_eval_is_retained():
    current = episode(bundle())
    current.run_round()
    observed = current.process_feedback()
    assert observed['events'] and 'record_hash' in observed['events'][0]
    assert observed['observed_quality']['loss'] == 1
    current.propose()
    payload = json.loads(current.engine.provider.requests[-1]['messages'][1]['content'])
    assert payload['process']['events']
    malformed = bundle().edit_role('repairer', method('    return {"unexpected":ctx.get("phase")}\n'))
    failure = episode(malformed)
    result = failure.run_round()
    assert result.get('error') and failure.report()['quality']['success'] is False
    assert any(r.get('stage') == 'capability_evaluation_failure' for r in failure.report()['records'])


def test_real_learning_origin_transfers_and_training_cost_is_not_free(memory):
    class LearningProvider(Provider):
        def generate(self, request):
            if request['messages'][0]['content'].startswith('fixture fixed learner'):
                self.calls += 1
                self.used_tokens += 100
                self.requests.append(copy.deepcopy(request))
                return {'role':'reader','source':NEW_READER,'defect':'Engineering method origin test'}
            return super().generate(request)
    stream = TwoScaleEvolution(bundle(), memory, within=False)
    engine = ProgramAgent(LearningProvider(), phase='repair', env=Environment(),
                          max_calls=2,max_replays=4,max_queries=2)
    training = stream.begin(engine, task_key='training-source', split='train', namespace='unit-only')
    training.run_round()
    candidate, _ = stream.propose_between_tasks(training, training.process_feedback())
    plan = stream.declare_transfer(training, candidate, ['fresh-a','fresh-b'], episode(bundle()).limits)
    trials = [actual_pair(bundle(), candidate, key, 'development_validation')[0] for key in ('fresh-a','fresh-b')]
    memory.promote(plan, trials)
    stream.finish_training(training)
    stream.finish_training(training)  # Sealing the exact same episode is idempotent.
    costs = memory.cost_ledger()
    assert costs['training_episodes']['model_calls'] == 1
    assert costs['training_episodes']['tokens'] == 100
    assert costs['cross_task_validation']['replays'] == 4
    assert costs['total_learning']['replays'] == 5
    assert memory.checkout().reader == NEW_READER
    training.run_round()
    with pytest.raises(ValueError):
        stream.finish_training(training)  # An already sealed ledger cannot be overwritten.


def test_failed_cross_task_validation_keeps_all_costs_and_observed_tasks(memory):
    parent = bundle()
    candidate = parent.edit_role('relations', method('    return {"different":ctx.get("phase")}\n'))
    trials = [actual_pair(parent,candidate,key,'development_validation')[0] for key in ('a','b')]
    plan = memory.declare_validation(candidate,parent_hash=parent.hash,support_tasks=['support'],
                                     validation_tasks=['a','b'],budget=trials[0]['limits'])
    with pytest.raises(ValueError,match='No executed method utility'):
        memory.promote(plan,trials)
    assert memory.checkout().hash == parent.hash
    assert memory.cost_ledger()['cross_task_validation']['replays'] == 4
    assert {'support','a','b'} <= memory.observed_tasks()


def test_successful_task_does_not_pay_for_more_local_self_edits():
    current = episode(bundle().edit_role('reader',NEW_READER))
    current.run_round()
    calls = current.engine.calls
    candidate, result = current.propose()
    assert candidate is None and result['deferred'] and current.engine.calls == calls


def test_interrupted_local_probe_keeps_old_success_and_charges_without_gain():
    class UnknownProvider(Provider):
        blocked_unknown = False
        def generate(self,request):
            self.calls += 1
            self.blocked_unknown = True
            raise RuntimeError('Synthetic unresolved request; no retry')
    old = bundle().edit_role('reader',NEW_READER)
    bad = old.edit_role('reader',method('    return api.ask("fixture interruption", {"task_input":ctx["task_input"]})\n'))
    current = episode(old)
    def factory(source,b,limits,label):
        cls = Provider if label == 'old' else UnknownProvider
        model = cls(source.engine.logical_tokens + limits['tokens'])
        return fork_episode(source,b,model,limits=limits,env=Environment())
    trial = current.test_candidate(bad,factory)
    assert not trial['accepted'] and trial['availability'] == 'unknown_request'
    assert current.bundle.hash == old.hash
    assert current.engine.calls == 1 and current.engine.incumbent['outcome']['success']


def test_default_learner_receives_real_role_api_contract_without_host_ids():
    class ContractProvider(Provider):
        def generate(self,request):
            self.calls += 1
            self.requests.append(copy.deepcopy(request))
            return {'source':None,'reason':'Engineering contract inspection only'}
    seed = CapabilityBundle.seed()
    engine = ProgramAgent(ContractProvider(),phase='repair',env=Environment(),max_calls=2)
    current = CapabilityEpisode(engine,seed,task_key='host-only-case',split='train',namespace='unit-only')
    current.propose([])
    payload = json.loads(engine.provider.requests[0]['messages'][1]['content'])
    assert payload['capability_api']['modifier'] == ['ask','budget']
    assert 'role_results' in payload['method_contract']
    assert 'host-only-case' not in json.dumps(payload)


def test_resumed_learning_can_explicitly_observe_frozen_prior_process_events():
    first=episode(bundle())
    first.run_round()
    resumed=CapabilityEpisode(first.engine,bundle(),task_key='unit-task',split='train',namespace='unit-only')
    assert resumed.process_feedback()['events']==[]
    prior=resumed.process_feedback(include_prior=True)
    assert prior['events'] and prior['observed_quality']['loss']==1
    assert any(e['observed_event']['stage']=='actual_evaluation' for e in prior['events'])

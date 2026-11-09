"""Executed neutral ancestry and strict total budget, not score evidence."""
import copy
from types import SimpleNamespace
import pytest

from v28_rsi.repair_archive import RepairArchivePolicy, RepairArchive, residual_feedback, absorb_exploration
from v28_rsi.three_capabilities import ThreeCapabilityEpisode
from v28_rsi.declarative_agent import fork_declarative
from v28_rsi.program_agent import ProgramAgent
from test_three_capabilities import Provider, Environment


def edit(parent, target, updates):
    return parent.apply({'target': target, 'updates': updates,
        'defect': 'An actually observed unresolved query scope', 'evidence_refs': ['fixture'],
        'expected_effect': 'Execute the alternative query scope'})


def root():
    engine = ProgramAgent(Provider(), phase='repair', env=Environment(),
                          max_calls=16, max_replays=8, max_queries=4)
    return ThreeCapabilityEpisode(engine, RepairArchivePolicy.seed(),
        task_key='fixture', split='train', namespace='archive')


def fork(source, policy, call_limit=4):
    limits = source.remaining()
    limits['model_calls'] = call_limit
    p = Provider()
    p.config.max_total_tokens = source.engine.logical_tokens + limits['tokens']
    return fork_declarative(source, policy, p, limits=limits, env=Environment())


def test_guidance_only_edit_cannot_claim_an_execution_mutation():
    seed = RepairArchivePolicy.seed()
    with pytest.raises(ValueError): edit(seed, 'reader', {'append_rules': ['Query after repair']})
    child = edit(seed, 'reader', {'query_scope': 'after_recorded_trial'})
    assert isinstance(child, RepairArchivePolicy)
    assert child.export()['lineage'][-1]['parent_policy'] == seed.policy_hash


def test_neutral_child_executes_is_archived_and_can_generate_a_grandchild():
    source = root()
    child = edit(source.policy, 'reader', {'query_limit': 1})
    branch = fork(source, child)
    branch.run_round()
    report = absorb_exploration(source, branch)
    archive = RepairArchive()
    node = archive.add(child, report, parent_hash=source.policy.policy_hash)
    assert node['viable_exploration'] and not node['quality']['success']
    assert not node['promoted_best']
    inherited, status = archive.transfer(source.policy)
    assert inherited.policy_hash == child.policy_hash and status == 'unverified_exploratory_transfer'
    grandchild = edit(inherited, 'repairer', {'candidate_limit': 2})
    assert grandchild.export()['lineage'][-1]['parent_policy'] == child.policy_hash
    assert source.engine.calls == report['cost']['model_calls'] == 4
    assert source.engine.replays == 1
    assert source.policy.policy_hash != child.policy_hash  # Official root was never promoted.


def test_total_budget_cannot_be_reused_after_absorption():
    source = root()
    branch = fork(source, source.policy)
    branch.run_round()
    absorb_exploration(source, branch)
    assert source.remaining()['model_calls'] == 12
    # Reusing the same old branch is neither a new matching state nor free work.
    with pytest.raises(ValueError): absorb_exploration(source, branch)


def test_state_changes_are_not_labelled_component_credit_or_goal_success():
    records = [{'stage': 'actual_evaluation', 'receipt': {
        'proposal_id': 'r', 'proposal': {'changes': [{'name': 'fixture'}]},
        'outcome': {'success': False, 'absolute_error': 1, 'errors': [],
                    'public_diagnostics': {'network': 'connected'}}}}]
    packet = residual_feedback({'network': 'off'}, records)
    assert packet['trials'][0]['public_state_changes']['network']['after_plan'] == 'connected'
    assert packet['trials'][0]['goal']['success'] is False
    archive = RepairArchive()
    with pytest.raises(ValueError): archive.add(RepairArchivePolicy.seed(), {}, split='test')


def test_real_driver_chains_executed_descendants_and_debits_learning(monkeypatch, tmp_path):
    import json
    from run_attribution import save
    import run_repair_archive_trial as runner
    class Gate:
        stop = False
        def __init__(self): self.out = tmp_path
        def generate(self, folder, request):
            system = request['messages'][0]['content']
            payload = json.loads(request['messages'][1]['content'])
            save(folder / 'CACHE.json', {'logical_tokens': 100, 'reused_from': 'offline_fixture'})
            if system.startswith('Improve the CURRENT'):
                config = payload['policy']['capabilities']
                target, updates = ('reader', {'query_scope': 'after_recorded_trial'}) if config['reader']['query_scope'] == 'initial' else ('repairer', {'candidate_limit': 2})
                return {'target': target, 'updates': updates, 'defect': 'Observed fixture limitation',
                        'expected_effect': 'Execute a different fixture method',
                        'evidence_refs': [payload['observed_process']['events'][0]['record_hash']]}
            if system.startswith('Select up to'):
                if 'Additionally return proposal_id' in system and payload.get('trials'):
                    return {'queries': [{'name': 'fixture_probe', 'arguments': {}}],
                            'proposal_id': payload['trials'][0]['proposal_id']}
                return {'queries': []}
            if system.startswith('Analyze causal'): return {'hypotheses': [], 'relations': []}
            if system.startswith('Compare the causal'): return {'priorities': []}
            if system.startswith('Propose one'):
                return {'changes': [{'name': 'second' if payload['current_search_receipts'] else 'first'}]}
            raise AssertionError(system[:80])
        def accounting(self, _): return {'logical_tokens': 100}
    class ProbeEnvironment(Environment):
        def diagnose_after(self, actions, name, arguments, requestor):
            return {'observed': True, 'state': 'after recorded fixture'}
    monkeypatch.setattr(runner, 'env', lambda _: ProbeEnvironment())
    row = {'ordinal': 0, 'stream_split': 'train', 'case_id': 'offline-fixture', 'task_id': 'host-fixture'}
    archive = RepairArchive()
    result = runner.drive(tmp_path, Gate(), row, 'accumulating_evolution', RepairArchivePolicy.seed(), None, archive)
    assert result['success'] is True
    assert len(result['iterations']) == 3
    assert result['total_logical_calls'] == 15
    assert len(archive.nodes) == 3
    assert archive.nodes[2]['parent_hash'] == archive.nodes[1]['policy_hash']
    assert not any(n['promoted_best'] for n in archive.nodes)


def test_forged_historical_proposal_id_cannot_trigger_a_probe():
    from v28_rsi.program_agent import InvocationAPI
    from v28_rsi.program_runtime import ImprovementProgram, ProgramError
    source = root()
    source.engine.contrastive_repair = True
    api = InvocationAPI(source.engine, ImprovementProgram(source.bundle.reader), 'negative_fixture')
    with pytest.raises(ProgramError, match='genuine recorded'):
        api.diagnose_after({'name': 'fixture'}, 'invented-model-id')
    assert source.engine.replays == source.engine.diagnostic_queries == 0

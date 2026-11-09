"""Offline full-flow checks; scripted proposals/outcomes are not RSI evidence."""
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

import run_complete_feedback_recovery as runner


def arguments():
    return SimpleNamespace(run='recovery', source='source52', stage='prepare',
        deadline=datetime.now(timezone.utc) + timedelta(hours=1), feedback_file=None,
        required_evidence_hash=[], exclude_prior_attempts=False, prepare_only=True)


def packet():
    plan = [{'requestor': 'user', 'name': 'ordered_action_' + str(index), 'arguments': {}} for index in range(12)]
    fact = {'stage': 'actual_evaluation', 'proposal': {'changes': plan},
        'outcome': {'interventions_executed': copy.deepcopy(plan),
            'tool_results': [{'name': action['name'], 'mutating': True, 'result': 'Complete result'} for action in plan],
            'public_diagnostics': {'full_final_state': 'Complete final observation'}, 'success': False, 'absolute_error': 1}}
    return {'events': [{'record_hash': runner.common.digest(fact), 'observed_event': fact}],
        'observed_quality': None, 'feedback_integrity': {'fixture_only': True, 'plan_prefix_truncation': False}}


def prepare_fixture(monkeypatch, root):
    from test_matched_failure_continuation import fixture_source
    rt, source, native = fixture_source(root)
    monkeypatch.setattr(runner.common, 'study', lambda name: root / name)
    monkeypatch.setattr(runner.common, 'historical_unknowns', lambda: set())
    monkeypatch.setattr(runner.common, 'runtime', lambda: rt)
    supplied = packet()
    monkeypatch.setattr(runner, 'build_feedback', lambda source, args: copy.deepcopy(supplied))
    return rt, source, native, supplied


def test_complete_packet_reaches_all_new_generators_without_slicing_and_costs_match(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='complete_recovery_') as temporary:
        root = Path(temporary)
        rt, _, _, supplied = prepare_fixture(monkeypatch, root)
        settings = arguments()
        out = runner.prepare(settings)
        protocol = runner.common.read(out / 'protocol.json')
        assert not rt.created
        assert protocol['maximum_new_logical_calls'] == 40
        assert protocol['maximum_new_tokens'] == 1800000
        assert all(row['conservative_input_output_reservation'] < 150000 for row in
                   runner.common.read(out / 'GENERATION_REQUEST_SIZE_PREFLIGHT.json')['requests'])
        runner.generate(settings)
        assert len(rt.created) == 4
        for label in ('fixed_one', 'recursive_meta', 'fixed_two', 'recursive_child'):
            report = runner.common.read(out / 'learning' / label / 'REPORT.json')
            requests = [row['request'] for row in report['records'] if 'request' in row]
            assert len(requests) == 1
            body = json.loads(requests[0]['messages'][1]['content'])
            visible = body['observed_process']['events'][0]['observed_event']
            assert visible['proposal']['changes'] == supplied['events'][0]['observed_event']['proposal']['changes']
            assert len(visible['outcome']['tool_results']) == 12
            assert visible['proposal']['changes'][-1]['name'] == 'ordered_action_11'
            assert report['cost']['model_calls'] == 1 and report['cost']['replays'] == report['cost']['queries'] == 0
        summary = runner.common.read(out / 'GENERATION_SUMMARY.json')
        assert summary['fixed_two_cost']['model_calls'] == summary['recursive_cost']['model_calls'] == 2
        lineage = runner.common.read(out / 'RECURSIVE_LINEAGE.json')
        assert lineage['updater_function_changed'] and lineage['actual_successor_modifier_invoked']
        assert lineage['successor_actually_generated_descendant'] and lineage['same_parent_task_functions']
        original = runner.common.read(out / 'COMMON_PREFIX.json')
        candidate = runner.common.read(out / 'CANDIDATE_PREFIX.json')
        assert runner.facts_without_policies(original) == runner.facts_without_policies(candidate)
        assert original['merged_records'] == candidate['merged_records']
        frozen_arms = runner.common.read(out / 'ARMS.json')
        manifest_sha = runner.common.sha(out / 'CANDIDATES_FROZEN.json')
        # Semantic labels do not manually edit or select the research policies.
        runner.common.save(out / 'CANDIDATE_REVIEW.json', {'approved': True,
            'candidate_manifest_sha256': manifest_sha,
            'semantic_status': {'fixed_one': 'unknown', 'fixed_two': 'contradicted',
                                'recursive_meta': 'contradicted', 'recursive_child': 'supported'}})
        runner.evaluate(settings)
        result = runner.common.read(out / 'RESULTS.json')
        assert result['denominator'] == 3 and result['task_cases'] == 1
        assert result['semantic_explanation_status']['recursive_meta'] == 'contradicted'
        assert not result['model_explanations_are_observed_facts']
        assert runner.common.read(out / 'ARMS.json') == frozen_arms
        assert result['new_logical_cost_including_generation']['model_calls'] <= 40
        assert result['new_logical_cost_including_generation']['tokens'] <= 1800000
        assert len(rt.created) == 7
        for label in runner.ARMS:
            report = runner.common.read(out / 'continuation' / label / 'REPORT.json')
            assert report['limits'] == runner.SUFFIX
            assert report['start_state_hash'] == protocol['prefix_state_hash']
            assert report['historical_prefix_cost'] == original['prefix_cost']
        for relative, expected in runner.common.read(out / 'CANDIDATES_FROZEN.json').items():
            runner.common.verify_file(out / relative, expected)
        for relative, expected in runner.common.read(out / 'PREDICTIONS_FROZEN.json').items():
            runner.common.verify_file(out / relative, expected)


def test_exact_review_is_required_and_started_generation_never_repeats(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='complete_recovery_') as temporary:
        root = Path(temporary)
        rt, _, _, _ = prepare_fixture(monkeypatch, root)
        settings = arguments()
        out = runner.prepare(settings)
        runner.generate(settings)
        count = len(rt.created)
        with pytest.raises(ValueError, match='never automatically repeated'):
            runner.generate(settings)
        runner.common.save(out / 'CANDIDATE_REVIEW.json', {'approved': True, 'candidate_manifest_sha256': 'wrong'})
        with pytest.raises(ValueError, match='exact candidate manifest'):
            runner.evaluate(settings)
        assert len(rt.created) == count and not (out / 'EVALUATION_STARTED.json').exists()


def test_wrong_repair_phase_target_is_mechanically_rejected_without_rewriting_raw(monkeypatch):
    from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
    parent = StrongLedgerPolicy.seed()
    raw = {'target': 'judger', 'updates': {'append_guidance': {'content': 'Unreachable phase'}}}
    result = {'generated': True, 'raw': raw, 'policy_hash': 'proposed', 'policy': {}, 'compiled_bundle_hash': 'proposed'}
    report = {'cost': {'model_calls': 1, 'tokens': 50, 'replays': 0, 'queries': 0}}
    monkeypatch.setattr(runner.common, 'proposal', lambda *args, **kwargs: (parent, copy.deepcopy(result), report))
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='complete_recovery_') as temporary:
        out = Path(temporary)
        chosen, actual, saved = runner.propose(out, None, None, parent, 'wrong_phase', {}, {}, None, None)
        assert chosen.policy_hash == parent.policy_hash
        assert not actual['generated'] and actual['phase_scope_rejected']
        assert actual['raw'] == raw and saved['cost']['model_calls'] == 1
        assert (out / 'learning/wrong_phase/PHASE_SCOPE_REJECTION.json').is_file()


def test_semantic_labels_are_audit_only_and_have_no_policy_override():
    assert runner.review_status({})['recursive_child'] == 'unknown'
    assert runner.review_status({'semantic_status': {'recursive_child': 'contradicted'}})['recursive_child'] == 'contradicted'
    with pytest.raises(ValueError, match='Semantic audit labels'):
        runner.review_status({'semantic_status': {'recursive_child': 'pick_this_prompt'}})

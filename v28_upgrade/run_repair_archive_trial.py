"""Repair-only fixed/reset/accumulating capability assay, one frozen stream."""
import argparse
import copy
import json
import os
from pathlib import Path
import traceback

import run_three_capability_trial as base
from run_attribution import HERE, save, load_config
from run_capability_pilot import study, read, sha
from v28_rsi.core import digest
from v28_rsi.declarative_agent import fork_declarative
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.repair import RepairSession
from v28_rsi.repair_prompt_trial import public
from v28_rsi.repair_archive import RepairArchivePolicy, RepairArchive, absorb_exploration, residual_feedback
from v28_rsi.three_capabilities import ThreeCapabilityEpisode, SCHEMA

ARMS = ('v28_fixed_repair', 'fixed_capabilities', 'reset_evolution', 'accumulating_evolution')
CAP = {'model_calls': 32, 'tokens': 700000, 'replays': 24, 'queries': 12}


def prepare(name, extra_cache_sources=(), test_ordinal=None, frozen_source=None):
    base.prepare(name, who_offset=3, phase='repair', repair_n=4)
    out = study(name)
    protocol = read(out / 'PROTOCOL.json')
    protocol.update(arms=ARMS, limits_per_arm_per_task=CAP,
        n_tasks=4, n_train=2, n_frozen_transfer=2,
        max_new_physical_calls=512, max_new_known_plus_reserved_tokens=6000000,
        scope='Four historically observed controlled tau2 development tasks. Two development tasks then two frozen-transfer tasks, not an official full-dialogue benchmark or new unseen test.',
        evolution='Fixed updater, executable task-capability evolution. Reset starts every update from seed; accumulating starts from the last viable executed descendant. Neutral children may seed further exploration, with no best-method promotion or gain claim. Final native outcomes are the endpoint.',
        neutrality='Novel executable methods with real clean replay can enter exploratory archive without immediate goal gain. Arbitrary state changes, lower cost or a new hash do not count as task utility.',
        feedback='Complete actual events plus plan-level public state deltas, goal status and initial-versus-post-repair query scope. No per-action causal credit invented.',
        selection='Same frozen hash order as prior pilot, extended to the fourth task without reading outcomes. All failures stay in denominator.',
        transfer='Select and freeze separate reset/accumulating policies before either held-out task; neither held-out result modifies an archive.',
        within_task='Every speculative descendant runs in an isolated fork. All proposal and execution costs debited from the root total; root output uses protected native outcome ranking.',
        no_updater_self_modification=True)
    if test_ordinal is not None:
        cohort = read(out / 'COHORT.json')
        selected = [r for r in cohort['repair'] if r['ordinal'] == test_ordinal]
        if len(selected) != 1 or selected[0]['stream_split'] != 'test' or not frozen_source:
            raise ValueError('Continuation must select one predeclared held-out row and frozen policies')
        cohort['repair'] = selected
        save(out / 'COHORT.json', cohort)
        prior = study(frozen_source)
        policies = {arm: read(prior / ('FROZEN_' + arm + '.json'))
                    for arm in ('reset_evolution','accumulating_evolution')}
        save(out / 'TRANSFER_POLICIES.json', {'source': frozen_source, 'policies': policies,
            'pins': {arm: sha(prior / ('FROZEN_' + arm + '.json')) for arm in policies},
            'interpretation': 'Policies fixed before source held-out evaluation. Runtime/grounding fixes shared by all arms. No learning in this continuation.'})
        protocol.update(n_tasks=1, n_train=0, n_frozen_transfer=1,
            max_new_physical_calls=128, max_new_known_plus_reserved_tokens=2800000,
            selection='Predeclared fourth task not dispatched in either source batch due network stop; selected by availability, not by success.',
            scope='One held-out task with pre-frozen development policies and a shared runtime fix. Not a complete four-task matrix or statistical generalization evidence.')
    path = Path(__file__)
    rel = path.relative_to(HERE.parent).as_posix()
    target = out / 'code_snapshot' / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
    protocol['code'][rel] = sha(path)
    save(out / 'PROTOCOL.json', protocol)
    caches = []
    for source_name in ('three_capability_real_66', 'three_capability_real_67', *extra_cache_sources):
        prior = study(source_name)
        caches.append({'source': source_name,
            'prediction_seal': sha(prior / 'PREDICTIONS_FROZEN.json'),
            'files': {p.relative_to(prior).as_posix(): sha(p) for p in prior.rglob('*.json')
                      if p.name in {'api.json', 'CACHE.json', 'REQUEST.json', 'RESULT.json'} and 'code_snapshot' not in p.parts}})
    save(out / 'CACHE_SOURCES.json', caches)
    save(out / 'SEED_POLICY.json', RepairArchivePolicy.seed().export())
    save(out / 'INPUTS_FROZEN.json', {p.relative_to(out).as_posix(): sha(p)
        for p in out.rglob('*.json') if p.name != 'INPUTS_FROZEN.json' and 'code_snapshot' not in p.parts})
    print('ARCHIVE_TRIAL_FROZEN', name, flush=True)


def env(row):
    return base.BoundedEnvironment(base.environment(row['task_id']), replay_cap=24, query_cap=12)


def root_episode(gate, folder, row, policy, diagnosis):
    model = base.Model(gate, folder / 'root_model', calls=32, token_cap=700000)
    engine = ProgramAgent(model, phase='repair', env=env(row), diagnosis=diagnosis,
        max_calls=32, max_replays=24, max_queries=12, host_paired_revisions=True,
        evidence_feedback=True, contrastive_repair=True)
    root = ThreeCapabilityEpisode(engine, policy, task_key=row['case_id'], split=row['stream_split'],
        namespace='repair_archive', within=True, recursive=False)
    return root


def drive(out, gate, row, arm, initial, diagnosis, archive):
    folder = out / 'repair' / str(row['ordinal']) / arm
    root = root_episode(gate, folder, row, initial, diagnosis)
    active = initial
    iterations, errors, tried = [], [], set()
    seed = RepairArchivePolicy.seed()
    for generation in range(8):
        config = active.export()['capabilities']
        reader_calls = min(config['reader']['query_rounds'], config['reader']['query_limit'], root.remaining()['queries'])
        minimum = 2 + reader_calls + config['repairer']['candidate_limit'] + 2 * config['judger']['review_passes']
        if root.remaining()['model_calls'] < minimum or root.remaining()['replays'] <= 0 or root.engine.provider.blocked_unknown:
            break
        before = root.cost()
        evidence = [r for r in root.engine.records if r.get('stage') in
                    {'actual_evaluation', 'read_only_tool_observation', 'post_intervention_observation'}]
        execution_key = digest({'bundle': active.compile().hash, 'facts': evidence})
        if execution_key in tried:
            break
        tried.add(execution_key)
        limits = root.remaining()
        # A generation needs only one full task round; do not give it the whole
        # call balance and accidentally spend the next revision's allowance.
        limits['model_calls'] = min(limits['model_calls'], max(4, minimum))
        label = 'generation_%02d' % generation
        model = base.Model(gate, folder / label / 'model', calls=limits['model_calls'],
                           token_cap=root.engine.logical_tokens + limits['tokens'])
        branch = fork_declarative(root, active, model, limits=limits, env=env(row))
        try:
            branch.run_round()
        except Exception as exc:
            errors.append({'generation': generation, 'type': type(exc).__name__, 'message': str(exc)})
        finally:
            report = branch.report()
            save(folder / label / 'BRANCH_REPORT.json', report)
            absorb_exploration(root, branch)
        node = None
        if row['stream_split'] == 'train' and arm != 'fixed_capabilities':
            parent = active.export()['lineage'][-1]['parent_policy'] if active.export()['lineage'] else None
            node = archive.add(active, report, parent_hash=parent,
                origin='seed' if active.policy_hash == seed.policy_hash else 'executed_descendant')
        iterations.append({'generation': generation, 'policy_hash': active.policy_hash,
            'parent_policy': node['parent_hash'] if node else None,
            'quality': report['quality'], 'cost': report['cost'],
            'viable_exploration': node['viable_exploration'] if node else None,
            'best_method_promotion': False})
        save(folder / 'PROGRESS.json', {'iterations': iterations, 'root': root.report(),
             'total_cost': root.cost(), 'active_policy': active.export(), 'errors': errors})
        if root.engine.incumbent['outcome'].get('success') or root.engine.provider.blocked_unknown:
            break
        if row['stream_split'] == 'test' or arm == 'fixed_capabilities':
            if root.cost() == before: break
            continue
        if root.remaining()['model_calls'] < 5:
            break
        # Neutral descendants may continue as exploratory parents. They do not
        # pass protected best-method admission and are never labelled a gain.
        if arm == 'reset_evolution':
            parent_policy = seed
        elif node and node['viable_exploration']:
            parent_policy = active
        else:
            parent_policy, _ = archive.transfer(seed)
        learner = ThreeCapabilityEpisode(root.engine, parent_policy,
            task_key=row['case_id'], split='train', namespace='repair_archive', within=True, recursive=False)
        packet = base.learning_packet(root, (row['case_id'], row['task_id']))
        packet['residual_execution_table'] = public(residual_feedback(
            root.engine.initial_public_diagnostics, root.engine.records), (row['case_id'], row['task_id']))
        packet['archive_status'] = [{k: copy.deepcopy(n[k]) for k in
            ('policy_hash', 'parent_hash', 'quality', 'viable_exploration', 'novel_behavior', 'origin')}
            for n in archive.nodes]
        current = parent_policy.export()['capabilities']
        packet['differing_execution_options'] = {role: {key: [v for v in choices if v != current[role][key]]
            for key, choices in fields.items()} for role, fields in SCHEMA.items()}
        save(folder / label / 'FEEDBACK.json', packet)
        try:
            candidate, raw = learner.propose(packet)
            save(folder / label / 'PROPOSAL.json', raw)
            if (candidate is None and raw.get('rejection') and not root.engine.provider.blocked_unknown
                    and root.remaining()['model_calls'] >= 5):
                # A new request with a genuine compiler rejection is a bounded
                # semantic correction, never a retry of an unknown HTTP body.
                packet['observed_update_rejection'] = copy.deepcopy(raw)
                save(folder / label / 'PROPOSAL_REJECTED.json', raw)
                candidate, raw = learner.propose(packet)
                save(folder / label / 'PROPOSAL_CORRECTION.json', raw)
        except Exception as exc:
            errors.append({'generation': generation, 'stage': 'learning', 'type': type(exc).__name__, 'message': str(exc)})
            break
        if candidate is None:
            # Do not repeatedly ask an unchanged failed updater at identical
            # state; use the remaining resource for the current task method.
            save(folder / label / 'DECLINED.json', {'reason': raw})
            arm = 'fixed_capabilities'
            continue
        proposed = learner.policy_for(candidate)
        if arm == 'accumulating_evolution' and not (node and node['viable_exploration']):
            # The candidate still starts from the explicit chosen archived
            # parent, rather than silently inheriting an invalid method.
            assert proposed.export()['lineage'][-1]['parent_policy'] == parent_policy.policy_hash
        active = proposed
        if root.cost() == before: break
    result = root.report()
    result.update(total_logical_calls=root.engine.calls, total_logical_tokens=root.engine.logical_tokens,
        total_replays=root.engine.replays, total_queries=root.engine.diagnostic_queries,
        success=bool(root.engine.incumbent['outcome'].get('success')),
        unknown_reserved_tokens=root.engine.provider.unknown_reserved_tokens,
        observed_best=root.engine.incumbent, active_exploratory_policy=active.export(),
        iterations=iterations, errors=errors, best_method_promotion=False)
    save(folder / 'RESULT.json', result)
    return result


def restore_caches(gate, configs):
    for cfg in configs:
        prior = study(cfg['source'])
        assert sha(prior / 'PREDICTIONS_FROZEN.json') == cfg['prediction_seal']
        for rel, pin in cfg['files'].items(): assert sha(prior / rel) == pin
        for p in prior.rglob('api.json'):
            if p.relative_to(prior).as_posix() not in cfg['files']: continue
            for receipt in read(p)['receipts']:
                if receipt['status'] != 'COMPLETE': continue
                raw = p.parent / 'RESULT.json'
                key, tokens = receipt['request_hash'], receipt['usage']['total_tokens']
                if raw.exists() and digest(read(raw)) == receipt.get('parsed_response_hash'):
                    gate.bank[key] = (read(raw), tokens, cfg['source'] + '/' + str(p.parent.relative_to(prior)))
                elif receipt.get('output_valid') is False:
                    gate.invalid_bank[key] = (tokens, str(p.parent))
        base.register_cached_completions(prior, cfg['files'], gate)


def execute(name):
    out = study(name)
    for rel, pin in read(out / 'INPUTS_FROZEN.json').items(): assert sha(out / rel) == pin
    protocol = read(out / 'PROTOCOL.json')
    for rel, pin in protocol['code'].items(): assert sha(HERE.parent / rel) == pin
    with (out / 'STARTED.json').open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'no_restart': True}, f)
    load_config()
    from v28_rsi.pooled_http import install
    install()
    base.transport.transport.MAX_CALLS = protocol['max_new_physical_calls']
    base.transport.transport.MAX_TOKENS = protocol['max_new_known_plus_reserved_tokens']
    gate = base.transport.GuardedGate(out)
    restore_caches(gate, read(out / 'CACHE_SOURCES.json'))
    rows = read(out / 'COHORT.json')['repair']
    seed = RepairArchivePolicy.seed()
    archives = {a: RepairArchive() for a in ('reset_evolution', 'accumulating_evolution')}
    frozen, predictions = {}, []
    if (out / 'TRANSFER_POLICIES.json').exists():
        transfer = read(out / 'TRANSFER_POLICIES.json')
        for arm, value in transfer['policies'].items():
            frozen[arm] = RepairArchivePolicy.from_dict(value['policy'])
            save(out / ('FROZEN_' + arm + '.json'), value)
    for row in rows:
        index = row['ordinal']
        if row['stream_split'] == 'test' and not frozen:
            for arm, archive in archives.items():
                policy, reason = archive.transfer(seed)
                frozen[arm] = policy
                save(out / ('FROZEN_' + arm + '.json'), {'policy': policy.export(), 'reason': reason,
                    'validated_generalization': False})
        print('ARCHIVE_TASK', index, row['stream_split'], flush=True)
        ctx = read(out / 'native_contexts' / (str(index) + '.json'))
        diagnosis = public(ctx['task_input'].get('v28_diagnosis'), (row['task_id'], row['case_id']))
        item = {'ordinal': index, 'split': row['stream_split']}
        for arm in ARMS:
            folder = out / 'repair' / str(index) / arm
            if gate.stop:
                result = {'success': False, 'error': 'Batch unavailable', 'total_logical_calls': 0, 'total_logical_tokens': 0}
            elif arm == 'v28_fixed_repair':
                model = base.Model(gate, folder / 'model', calls=32, token_cap=700000)
                session = RepairSession(model, env(row), mode='fixed_u', max_calls=32, rounds=12, diagnosis=diagnosis)
                try: result = session.run()
                except Exception as exc: result = dict(session.result(), error={'type': type(exc).__name__, 'message': str(exc)})
                result.update(success=bool(result['best']['outcome'].get('success')),
                    total_logical_calls=model.calls, total_logical_tokens=model.used_tokens)
                save(folder / 'RESULT.json', result)
            else:
                archive = archives.get(arm, RepairArchive())
                initial = seed
                if row['stream_split'] == 'test' and arm in frozen:
                    initial = frozen[arm]
                elif arm == 'accumulating_evolution' and archive.nodes:
                    initial, _ = archive.transfer(seed)
                try: result = drive(out, gate, row, arm, initial, diagnosis, archive)
                except Exception as exc:
                    # Retain failures in denominator and all durable request
                    # journals. Never restart a failed arm automatically.
                    result = {'success': False, 'error': {'type': type(exc).__name__, 'traceback': traceback.format_exc()}}
                    save(folder / 'RESULT.json', result)
            item[arm] = result
            print('ARCHIVE_ARM_DONE', index, arm, result.get('success'), result.get('total_logical_calls'), flush=True)
            for label, archive in archives.items(): save(out / ('ARCHIVE_' + label + '.json'), archive.nodes)
        predictions.append(item)
        save(out / 'PREDICTIONS_PARTIAL.json', predictions)
    save(out / 'PREDICTIONS.json', predictions)
    save(out / 'PREDICTIONS_FROZEN.json', {'sha256': sha(out / 'PREDICTIONS.json'), 'all_failures_retained': True})
    scores = {split: {arm: {'n': 0, 'success': 0, 'calls': 0, 'tokens': 0} for arm in ARMS}
              for split in ('all', 'train', 'test')}
    for item in predictions:
        for split in ('all', item['split']):
            for arm in ARMS:
                target, result = scores[split][arm], item[arm]
                target['n'] += 1
                target['success'] += int(bool(result.get('success')))
                target['calls'] += result.get('total_logical_calls', 0)
                target['tokens'] += result.get('total_logical_tokens', 0)
    save(out / 'RESULTS.json', {'scores': scores, 'scope': protocol['scope'],
        'ledger': read(out / 'GLOBAL_LEDGER.json') if (out / 'GLOBAL_LEDGER.json').exists() else {},
        'interpretation': 'Neutral ancestry is not utility. Compare accumulating with reset and frozen controls; held-out result is a small development transfer assay.'})
    print('ARCHIVE_COMPLETE', json.dumps(scores), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--stage', choices=['prepare', 'execute'], required=True)
    parser.add_argument('--cache-source', action='append', default=[])
    parser.add_argument('--test-ordinal', type=int)
    parser.add_argument('--frozen-source')
    args = parser.parse_args()
    if args.stage == 'prepare': prepare(args.run, args.cache_source, args.test_ordinal, args.frozen_source)
    else: execute(args.run)

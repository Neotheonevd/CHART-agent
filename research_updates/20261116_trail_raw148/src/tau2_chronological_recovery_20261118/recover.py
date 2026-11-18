"""Finish a terminal, paid-for pair after a checkpoint write was interrupted.

No model transport is instantiated. Original receipts, the partial write and
all completed pair seals are preserved. Commit missing metadata only after a
native replay, a prefix check against the partial write, and a ledger check.
"""
import json
import os
import shutil
import socket
import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tau2_chronological_20261117'))
import online_study as study

ROOT = study.ROOT
RUN = ROOT / 'runs/tau2_chronological114_live_20261117_01'
OUT = ROOT / 'runs/tau2_chronological_checkpoint_recovery97_20261118_01'
load, sha, save = study.load, study.sha, study.save


def add_bytes(target, data):
    if target.exists():
        assert target.read_bytes() == data, target
        return
    with target.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def main():
    p, rows = study.verify(RUN)
    pairs = load(RUN / 'PAIRS.json')
    marker = load(RUN / 'BATCH_013_STARTED.json')
    assert len(pairs) in (96, 97) and marker['first'] == 96 and marker['n'] == 8
    assert sha(RUN / 'PROTOCOL.json') == marker['protocol_sha256']
    row, prefix = rows[96], pairs[:96]
    case_folder = RUN / row['case']
    full, frozen = (case_folder / arm for arm in study.ARMS)
    assert all(not (RUN / later['case']).exists() for later in rows[97:])
    OUT.mkdir(exist_ok=True)
    scratch = OUT / 'derived'
    scratch.mkdir(exist_ok=True)
    before_file = OUT / 'BEFORE.json'
    if not before_file.exists():
        assert len(pairs) == 96 and not (case_folder / 'PAIR_FROZEN.json').exists()
        save(before_file, dict(protocol_sha256=sha(RUN / 'PROTOCOL.json'), prefix_pairs_sha256=sha(RUN / 'PAIRS.json'),
            original_files={str(f.relative_to(case_folder)): sha(f) for f in case_folder.rglob('*') if f.is_file()},
            interruption='Prior handle exited during serialized feedback write after complete native evaluation.'))
    pins = load(before_file)['original_files']
    for relative, pin in pins.items():
        assert sha(case_folder / relative) == pin
    frozen_sim = load(frozen / 'TRAJECTORY_FROZEN.json')
    assert study.digest(frozen_sim['simulation']) == frozen_sim['sha256']
    evaluated = load(frozen / 'EVALUATED_SIMULATION.json')
    messages = evaluated['messages']
    assert messages == frozen_sim['simulation']['messages']
    live = load(frozen / 'LIVE_TRAJECTORY.json')
    def without_indices(message):
        return {k: v for k, v in message.items() if k not in ('timestamp', 'turn_idx')}
    assert len(messages) == len(live) and all(without_indices(a) == without_indices(b) for a,b in zip(messages,live,strict=True))
    # The orchestrator preserves raw turn indices. The evaluated simulation sets
    # them on separate copies and has the final aligned timestamps.
    def raw_rows(final_rows, live_rows):
        return [dict(item, turn_idx=raw['turn_idx']) for item,raw in zip(final_rows,live_rows,strict=True)]
    assert load(full / 'LAST_TRAJECTORY.json')['messages'] == raw_rows(load(full / 'EVALUATED_SIMULATION.json')['messages'],load(full / 'LIVE_TRAJECTORY.json'))
    recovered_rows = raw_rows(messages,live)
    save(scratch / 'LAST_TRAJECTORY.json', dict(messages=recovered_rows, sha256=study.digest(recovered_rows), status='scored'))
    for name in ('RESPONSE_SEQUENCE.json','UUID_TAPE.json','EVALUATED_SIMULATION.json','INITIAL_PROMPTS.json'):
        add_bytes(scratch / name, (frozen / name).read_bytes())
    streams = {arm: study.restore(RUN, rows, prefix, arm) for arm in study.ARMS}
    before = deepcopy(streams['frozen_learning'])
    actual_before = load(frozen / 'EXPERIENCE_BEFORE.json')
    assert actual_before['snapshot'] == study.snapshot(before)
    safe = study.N.Task.model_validate(load(study.BASE / row['case'] / 'INFERENCE_TASK.json'))
    task = study.N.Task.model_validate(load(study.BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'))
    with ExitStack() as guard:
        for name in ('connect','connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Recovery is offline')))
        full_check = study.replay(full, row, streams['full_learning'], True)
        guard.enter_context(study.V.active('full'))
        guard.enter_context(patch.object(study.A, 'ProbeReplay', study.F.SequenceProbe))
        check = study.A.replay_branch(scratch, safe, task, streams['frozen_learning'], row['index'], False, policy_probe=True)
    cp = check['experience']
    assert not cp['observed'] and cp['before'] == actual_before['snapshot']
    assert study.snapshot(study.advance(deepcopy(before), cp, row['index'], False)) == cp['after']
    assert check['reward'] == evaluated['reward_info']['reward']
    save(scratch / 'EXPERIENCE.json', cp)
    pending = (frozen / 'EXPERIENCE.json.pending').read_bytes()
    assert len(pending) > 0 and (scratch / 'EXPERIENCE.json').read_bytes().startswith(pending)
    sequence = load(frozen / 'RESPONSE_SEQUENCE.json')
    assert len(sequence) == check['model_calls_replayed']
    receipt_proof = study.verify_network(frozen / 'network')
    ledger = load(frozen / 'network/api.json')
    assert not ledger['blocked_unknown'] and not ledger['unknown_reserved_tokens']
    expected_new = sorted((frozen / 'network/calls').glob('call_*'))
    assert [ROOT / item['origin'] for item in sequence if not item['cached']] == expected_new
    cached = [x for x in sequence if x['cached']]
    assert sequence[:len(cached)] == cached
    for entry,receipt in zip(sequence[len(cached):],ledger['receipts'],strict=True):
        assert entry['role'] == receipt['audit_role'] and entry['tokens'] == receipt['usage']['total_tokens']
    assert len(expected_new) == len(receipt_proof['ids']) == ledger['calls']
    assert receipt_proof['tokens'] == ledger['used_tokens']
    roles = list(p['role_call_caps'])
    accounting = dict(cached_calls=len(cached), cached_tokens=sum(x['tokens'] for x in cached),
        cached_roles={r: sum(x['role']==r for x in cached) for r in roles},
        cached_role_tokens={r: sum(x['tokens'] for x in cached if x['role']==r) for r in roles},
        new_calls=ledger['calls'], new_tokens=ledger['used_tokens'], unknown_reserved_tokens=0,
        roles={r:sum(x['role']==r for x in sequence) for r in roles}, actual_cost_cny=None)
    save(scratch / 'ACCOUNTING.json', accounting)
    result = dict(index=row['index'],case=row['case'],status='scored',error_type=None,reward=check['reward'],
        termination=evaluated['termination_reason'],calls=accounting['new_calls']+accounting['cached_calls'],
        tokens=accounting['new_tokens']+accounting['cached_tokens'],
        **accounting,prefix_end=load(frozen / 'PREFIX_END.json'))
    save(scratch / 'CASE_SUMMARY.json', result)
    budget = study.logical_budget(scratch,p)
    save(scratch / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, **budget, own_state_chain_verified=True,
        before_hash=study.digest(cp['before']), after_hash=study.digest(cp['after'])))
    derived = ('LAST_TRAJECTORY.json','EXPERIENCE.json','ACCOUNTING.json','CASE_SUMMARY.json','EXACT_REPLAY_AUDIT.json')
    for name in derived:
        add_bytes(frozen / name, (scratch / name).read_bytes())
    assert study.replay(frozen, row, before, False)['experience'] == cp
    proposed = {}
    original = study.checkpoint(study.BASE / row['case'] / 'full_learning')['before']
    for arm, proof in [('full_learning',full_check),('frozen_learning',check)]:
        item = load(case_folder / arm / 'CASE_SUMMARY.json')
        item.update(policy_changed=proof['experience']['policy_changed'], before_differs_from_old=proof['experience']['before']!=original)
        proposed[arm] = item
    record = dict(index=row['index'],case=row['case'],branches=proposed,
        files={str(f.relative_to(case_folder)):sha(f) for f in case_folder.rglob('*') if f.is_file() and f.name!='PAIR_FROZEN.json'})
    save(scratch / 'PAIR_FROZEN.json',record)
    add_bytes(case_folder / 'PAIR_FROZEN.json', (scratch / 'PAIR_FROZEN.json').read_bytes())
    next_pairs = prefix + [dict(index=row['index'],case=row['case'],pair_sha256=sha(case_folder / 'PAIR_FROZEN.json'))]
    if len(pairs) == 96:
        save(RUN / 'PAIRS.json',next_pairs)
    else:
        assert pairs == next_pairs
    summary = study.summarize(RUN, rows, next_pairs, None)
    proof = dict(passed=True, recovery_api_calls=0, existing_new_receipts=ledger['calls'], existing_new_tokens=ledger['used_tokens'],
        known_physical_calls_total=summary['new_calls'], known_physical_tokens_total=summary['new_tokens'], unknown=0,
        recovered_index=row['index'], replayed_control_calls=check['model_calls_replayed'], partial_checkpoint_prefix_bytes=len(pending),
        original_bytes_preserved=all(sha(case_folder / relative)==pin for relative,pin in pins.items()),
        official_rewards={arm:value['reward'] for arm,value in proposed.items()}, remaining=summary['remaining_pairs'],
        code_sha256=sha(Path(__file__)), protocol_sha256=sha(RUN / 'PROTOCOL.json'), pair_sha256=next_pairs[-1]['pair_sha256'])
    assert proof['original_bytes_preserved']
    save(OUT / 'RESULT.json',proof)
    save(scratch / 'BATCH_013_DONE.json',dict(error=None,completed_pairs=97,recovery='interrupted_batch_closed_after_offline_native_verification',
        next_unattempted_index=97, requested_pairs=8, completed_in_batch=1,proof_sha256=sha(OUT / 'RESULT.json')))
    add_bytes(RUN / 'BATCH_013_DONE.json',(scratch / 'BATCH_013_DONE.json').read_bytes())
    print(json.dumps(proof))


if __name__ == '__main__':
    main()

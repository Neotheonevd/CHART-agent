"""A frozen Who&When source transfer and two observable write hypotheses on archived Airline dialogues."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import candidates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NATIVE = ROOT.parent / 'ceri-research' / 'src' / 'tau2_v012_40f46d35'
RESULTS = NATIVE / 'data/tau2/results/final'
OUT = ROOT / 'runs/tau2_airline_transfer800_20261118_01'
RULES = ROOT / 'worktrees/followup_20261111/v28_upgrade'
sys.path.insert(0, str(RULES))
from draft_rsi import who_rejected_claims as policy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    wire = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode()
    if path.exists() and path.read_bytes() != wire:
        raise RuntimeError('A different sealed artifact exists at ' + str(path))
    path.write_bytes(wire)


def code():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in [*HERE.glob('*.py'), Path(policy.__file__), Path(policy.evidence.__file__),
                                                              Path(policy.evidence.transfers.__file__)]}


def prepare():
    upstream = read(ROOT.parent/'ceri-research/reports/TAU2_V012_SOURCE_AUDIT_20261116.json')
    sources = sorted(RESULTS.glob('*_airline_*_4trials.json'))
    assert len(sources) == 4 and upstream['commit'] == '40f46d3540dc95aca145ddecb0464fdd9a1e8c15'
    for f in sources:
        assert upstream['source_file_sha256'][f.relative_to(NATIVE).as_posix()] == sha(f)
    who = ROOT / 'runs/who_rejected_claims184_20261118_01'
    seals = read(who/'PROTOCOL.json')['code']
    assert seals[Path(policy.__file__).relative_to(ROOT).as_posix()] == sha(Path(policy.__file__))
    OUT.mkdir(exist_ok=False)
    contract = dict(native_commit=upstream['commit'], sources={f.name: sha(f) for f in sources}, code=code(),
        domain_files={p.relative_to(NATIVE).as_posix(): sha(p) for p in [
            NATIVE/'data/tau2/domains/airline/db.json', NATIVE/'data/tau2/domains/airline/tasks.json',
            NATIVE/'data/tau2/domains/airline/policy.md', NATIVE/'src/tau2/domains/airline/tools.py',
            NATIVE/'src/tau2/environment/environment.py', NATIVE/'src/tau2/evaluator/evaluator_env.py']},
        who_protocol_sha256=sha(who/'PROTOCOL.json'), expected=dict(archives=4, tasks=50, trials_per_task=4, dialogues=800),
        primary='Apply the frozen Who&When terminal-rejection rule to public customer and assistant turns in order. Tools are not speakers. No reference answer exists. Report graph and adjudicated source coverage and the native historical rewards by group. Airline has no labeled responsible speaker/step. No root accuracy metric.',
        repair='In a separate action-based test, suppress the latest write that duplicates the preceding successful identical write without an intervening repeat request, or the latest write of a kind explicitly refused in the most recent user message. The union also removes only its latest flagged write. Control removes the final successful write on the same flagged dialogues. At most one write removed per arm; following calls and speech fixed. Regenerate actual tool responses in the official environment and compare its final database. Use the unmodified archived rollout as the baseline and verify its database result before accepting any changed-case comparison.',
        endpoints='All four archives and all 800 rows reported separately. Use the official archived db_check only where available. Early terminations lacking a database grade remain unknown. Disclose any exact replay mismatch and downstream changes. No online interactions, no model calls, no new model success score.',
        exposure='The four filenames, public schema, native evaluator and domain policy were inspected before sealing. No Airline outcomes or per-dialogue content were examined to design this experiment.')
    save(OUT/'PROTOCOL.json', contract)
    save(OUT/'PROTOCOL_FROZEN.json', dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    p = read(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json') == read(OUT/'PROTOCOL_FROZEN.json')['sha256'] and p['code'] == code()
    assert all(sha(NATIVE/k) == h for k, h in p['domain_files'].items())
    assert all(sha(RESULTS/k) == h for k, h in p['sources'].items())
    return p


def public_rows(archive):
    for sim in read(RESULTS/archive)['simulations']:
        yield str(sim['task_id']), sim['trial'], candidates.public_view(sim['messages'])


def predict():
    protocol = verify()
    rows = []
    for archive in protocol['sources']:
        cohort = []
        for task, trial, view in public_rows(archive):
            result = candidates.proposals(view, policy)
            cohort.append(dict(archive=archive, task=task, trial=trial, public_sha256=candidates.digest(view), **result))
        counts = Counter(row['task'] for row in cohort)
        assert len(counts) == 50 and set(counts.values()) == {4} and len({(r['task'], r['trial']) for r in cohort}) == 200
        rows.extend(cohort)
    save(OUT/'PREDICTIONS.json', rows)
    save(OUT/'PREDICTIONS_FROZEN.json', {k: sha(OUT/k) for k in ('PROTOCOL.json', 'PREDICTIONS.json')})


def selected(row):
    groups = {name: [a['ref'] for a in row[name]] for name in ('duplicate', 'refusal')}
    groups['union'] = groups['duplicate'] + groups['refusal']
    result = {name: max(refs, key=lambda r: (r['message'], r['call'])) if refs else None for name, refs in groups.items()}
    result['last_write_on_flagged'] = row['last_success'] if result['union'] else None
    return result


def native_score(task, sim, changes, get_environment, EnvEvaluator, native_types):
    SimulationRun, AssistantMessage, UserMessage = native_types
    trajectory = SimulationRun.model_validate(sim).messages
    original = EnvEvaluator.calculate_reward(get_environment, task, trajectory).db_check.db_match
    values = {}
    downstream = {}
    for target in {(v['message'], v['call']) for v in changes.values() if v is not None}:
        env = get_environment()
        state = task.initial_state
        env.set_state(initialization_data=state.initialization_data if state else None,
                      initialization_actions=state.initialization_actions if state else None, message_history=[])
        new_trace = []
        changed = 0
        generated = {}
        skipped = set()
        for i, message in enumerate(trajectory):
            if isinstance(message, (AssistantMessage, UserMessage)) and message.tool_calls:
                kept = []
                for j, call in enumerate(message.tool_calls):
                    if (i, j) == target:
                        skipped.add(call.id)
                        continue
                    kept.append(call)
                    generated[call.id] = env.get_response(call)
                if kept or message.content:
                    new_trace.append(message.model_copy(update={'tool_calls': kept or None}))
            elif message.role == 'tool':
                if message.id in skipped:
                    skipped.remove(message.id)
                    continue
                actual = generated.pop(message.id)
                if (i > target[0]) and (actual.content != message.content or actual.error != message.error):
                    changed += 1
                new_trace.append(actual)
            else:
                new_trace.append(message)
        assert not skipped and not generated
        values[target] = EnvEvaluator.calculate_reward(get_environment, task, new_trace).db_check.db_match
        downstream[target] = changed
    return original, {k: (values[(v['message'], v['call'])] if v else original) for k, v in changes.items()}, {
        k: downstream[(v['message'], v['call'])] for k, v in changes.items() if v}


def grade():
    protocol = verify()
    assert all(sha(OUT/k) == h for k, h in read(OUT/'PREDICTIONS_FROZEN.json').items())
    frozen = read(OUT/'PREDICTIONS.json')
    sys.path[:0] = [str(NATIVE/'src'), str(NATIVE.parent/'tau2_protocol_20261116/deps')]
    with ExitStack() as guards:
        for method in ('connect', 'connect_ex'):
            guards.enter_context(patch.object(socket.socket, method, side_effect=AssertionError('Offline scoring')))
        guards.enter_context(patch.dict(os.environ, {'TAU2_DATA_DIR': str(NATIVE/'data')}))
        guards.enter_context(patch('dotenv.load_dotenv', return_value=False))
        guards.enter_context(patch.dict(sys.modules, {'polars': None}))
        from loguru import logger
        logger.remove()
        from tau2.domains.airline.environment import get_environment, get_tasks
        from tau2.data_model.message import AssistantMessage, UserMessage
        from tau2.data_model.simulation import SimulationRun
        from tau2.evaluator.evaluator_env import EnvironmentEvaluator
        tasks = {t.id: t for t in get_tasks()}
        output = []
        for archive in protocol['sources']:
            predictions = [r for r in frozen if r['archive'] == archive]
            for sim, r in zip(read(RESULTS/archive)['simulations'], predictions, strict=True):
                assert r['public_sha256'] == candidates.digest(candidates.public_view(sim['messages']))
                assert (r['task'], r['trial']) == (str(sim['task_id']), sim['trial'])
                ri = sim['reward_info'] or {}
                db = (ri.get('db_check') or {}).get('db_match')
                changes = selected(r)
                row = dict(archive=archive, task=r['task'], trial=r['trial'], archived_db=db, archived_reward=ri.get('reward'),
                           transferred=r['transfer'], graph_items=r['graph_items'], proposed={k: bool(v) for k, v in changes.items()},
                           status='unchanged' if not changes['union'] else 'missing_db_grade', db={k: db for k in changes},
                           changed_later_tool_outputs={})
                if db is not None and changes['union']:
                    try:
                        original, values, later = native_score(tasks[r['task']], sim, changes, get_environment,
                            EnvironmentEvaluator, (SimulationRun, AssistantMessage, UserMessage))
                    except (ValueError, TypeError, KeyError, AttributeError) as exc:
                        row.update(status='native_replay_error', error_type=type(exc).__name__,
                                   error_sha256=candidates.digest(str(exc)), db={k: None if v else db for k,v in changes.items()})
                    else:
                        if original == db:
                            row.update(status='native_verified', db=values, changed_later_tool_outputs=later)
                        else:
                            row.update(status='native_baseline_disagrees', db={k: None if v else db for k,v in changes.items()})
                output.append(row)
    save(OUT/'PAIRED.json', output)
    def summary(rows):
        known = sum(r['archived_db'] is not None for r in rows)
        arms = {}
        for arm in ('duplicate', 'refusal', 'union', 'last_write_on_flagged'):
            pairs = [r for r in rows if r['archived_db'] is not None and r['db'][arm] is not None]
            arms[arm] = dict(triggered=sum(r['proposed'][arm] for r in rows), paired=len(pairs),
                before=sum(r['archived_db'] for r in pairs), after=sum(r['db'][arm] for r in pairs),
                wins=sum(not r['archived_db'] and r['db'][arm] for r in pairs),
                losses=sum(r['archived_db'] and not r['db'][arm] for r in pairs),
                any_later_feedback_changes=sum(bool(r['changed_later_tool_outputs'].get(arm)) for r in rows))
        return dict(n=len(rows), unique_tasks=len({r['task'] for r in rows}), archive_db_known=known,
                    archive_successes=sum(r['archived_reward']==1 for r in rows), graph_evidence=sum(bool(r['graph_items']) for r in rows),
                    graph_registered=sum(r['transferred'] is not None for r in rows),
                    triggers_by_status=dict(Counter(r['status'] for r in rows)), arms=arms)
    total = summary(output)
    save(OUT/'SCORES.json', dict(protocol_sha256=sha(OUT/'PROTOCOL.json'), predictions_sha256=sha(OUT/'PREDICTIONS.json'),
         paired_sha256=sha(OUT/'PAIRED.json'), new_remote_calls=0, new_agent_dialogues=0, total=total,
         archives={k: summary([r for r in output if r['archive']==k]) for k in protocol['sources']}))
    print(total, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'predict', 'grade'))
    {'prepare': prepare, 'predict': predict, 'grade': grade}[parser.parse_args().stage]()

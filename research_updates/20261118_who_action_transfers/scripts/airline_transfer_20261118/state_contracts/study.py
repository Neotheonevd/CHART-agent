"""Seal prefix-only proposals before comparing native counterfactual database equality."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import re
import socket
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
import policy
sys.path.insert(0, str(HERE.parent))
import run as parent

OUT = parent.ROOT/'runs/tau2_airline_contracts800_20261118_01'
POLICY = parent.NATIVE/'data/tau2/domains/airline/policy.md'


def pins():
    return {p.relative_to(parent.ROOT).as_posix(): parent.sha(p) for p in HERE.glob('*.py')}


def prepare():
    p = parent.verify()
    OUT.mkdir(exist_ok=False)
    protocol = dict(sources=p['sources'], domain_commit=p['native_commit'], policy_sha256=parent.sha(POLICY),
        parent_protocol=parent.sha(parent.OUT/'PROTOCOL.json'), parent_codes=p['code'], new_codes=pins(), families=list(policy.FAMILIES),
        exposure='After recording the prior 800-dialogue coverage and the aggregate null result of generic write deduplication. The new contract derives from the official published policy, simulator schemas and tool specifications; no individual failure or score used to design it.',
        evidence='Only assistant tool calls, preceding tool replies paired by call ID, their explicit success, and the public domain-policy clock. Require matching reservation ID for state, exact flight/date for status, and user plus a single observed reservation for compensation. Do not preload the simulator database or task for proposals.',
        policy='Local competing explanations are that the targeted write is permitted or violates a public airline rule. Prohibit changed basic-economy itinerary, changed party size, checked-bag removal, cancellation or cabin change after verified departure, and cancellation or compensation only when all registered eligibility exclusions hold. Pure cabin changes can be valid for basic economy. Keep the archived action on missing evidence.',
        intervention='Primary fixed removal of the latest provably conflicting write. Five leave-one-rule-family-out arms and a control removing the last successful write on the same flagged dialogues. At most one write removed. For every flagged and graded dialogue require exact native unmodified database equality. Keep subsequent utterances and tool arguments fixed and regenerate downstream tool replies.',
        metric='Native end-of-dialogue database equality. Report all 800 entries, task-clustered changes and by original model; no repair success claim for interactive deployments. Emit and count unresolved cases explicitly. Positive effects must be considered alongside regressions and concentration on the same task.')
    parent.save(OUT/'PROTOCOL.json', protocol)
    parent.save(OUT/'PROTOCOL_FROZEN.json', dict(sha256=parent.sha(OUT/'PROTOCOL.json')))


def verify():
    p = parent.read(OUT/'PROTOCOL.json')
    assert parent.verify()['sources'] == p['sources'] and p['new_codes'] == pins()
    assert parent.sha(OUT/'PROTOCOL.json') == parent.read(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert parent.sha(POLICY) == p['policy_sha256'] and parent.sha(parent.OUT/'PROTOCOL.json') == p['parent_protocol']
    return p


def projection(messages):
    rows = []
    for m in messages:
        if m['role'] == 'assistant':
            rows.append(dict(role='assistant', tool_calls=[{k: c[k] for k in ('id', 'name', 'arguments')} for c in m.get('tool_calls') or []]))
        elif m['role'] == 'tool':
            rows.append({k: m[k] for k in ('role', 'id', 'content', 'error')})
        else:
            rows.append(dict(role=m['role']))
    return rows


def predict():
    p = verify()
    clock_text = re.search(r'The current time is ([\d-]+ [\d:]+) EST\.', POLICY.read_text(encoding='utf-8'))[1]
    rows = []
    for archive in p['sources']:
        for sim in parent.read(parent.RESULTS/archive)['simulations']:
            public = projection(sim['messages'])
            evidence, last = policy.candidates(public, datetime.fromisoformat(clock_text), parent.candidates.digest)
            rows.append(dict(archive=archive, task=str(sim['task_id']), trial=sim['trial'], public_sha256=parent.candidates.digest(public),
                             evidence=evidence, choices=policy.select(evidence, last)))
    assert len(rows) == len({(r['archive'],r['task'],r['trial']) for r in rows}) == 800
    parent.save(OUT/'PREDICTIONS.json', rows)
    parent.save(OUT/'PREDICTIONS_FROZEN.json', {n: parent.sha(OUT/n) for n in ('PREDICTIONS.json','PROTOCOL.json')})


def grade():
    p = verify()
    assert all(parent.sha(OUT/name) == h for name,h in parent.read(OUT/'PREDICTIONS_FROZEN.json').items())
    frozen = parent.read(OUT/'PREDICTIONS.json')
    sys.path[:0] = [str(parent.NATIVE/'src'),str(parent.NATIVE.parent/'tau2_protocol_20261116/deps')]
    output = []
    with ExitStack() as guards:
        for method in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket, method, side_effect=AssertionError('Offline scoring')))
        guards.enter_context(patch.dict(os.environ,{'TAU2_DATA_DIR':str(parent.NATIVE/'data')}))
        guards.enter_context(patch('dotenv.load_dotenv',return_value=False))
        guards.enter_context(patch.dict(sys.modules,{'polars':None}))
        from loguru import logger
        logger.remove()
        from tau2.domains.airline.environment import get_environment, get_tasks
        from tau2.data_model.message import AssistantMessage, UserMessage
        from tau2.data_model.simulation import SimulationRun
        from tau2.evaluator.evaluator_env import EnvironmentEvaluator
        tasks = {t.id:t for t in get_tasks()}
        for archive in p['sources']:
            cohort = [r for r in frozen if r['archive'] == archive]
            for sim,r in zip(parent.read(parent.RESULTS/archive)['simulations'],cohort,strict=True):
                assert r['public_sha256'] == parent.candidates.digest(projection(sim['messages']))
                assert (str(sim['task_id']),sim['trial']) == (r['task'],r['trial'])
                changes = r['choices']
                db = ((sim['reward_info'] or {}).get('db_check') or {}).get('db_match')
                row = dict(archive=archive,task=r['task'],trial=r['trial'], baseline=db, flags={k: bool(v) for k,v in changes.items()},
                           status='unchanged' if not changes['full'] else 'missing_grade',
                           adjudications={k: db for k in changes}, changed_feedback={})
                if changes['full'] and db is not None:
                    try:
                        original, values, downstream = parent.native_score(tasks[r['task']],sim,changes,get_environment,
                            EnvironmentEvaluator,(SimulationRun,AssistantMessage,UserMessage))
                    except (ValueError,TypeError,KeyError,AttributeError) as exc:
                        row.update(status='native_replay_error', error_type=type(exc).__name__, error_sha256=parent.candidates.digest(str(exc)))
                    else:
                        if original == db:
                            row.update(status='native_verified', adjudications=values, changed_feedback=downstream)
                        else:
                            row['status'] = 'native_baseline_disagrees'
                    if row['status'] != 'native_verified':
                        row['adjudications'] = {k: None if v else db for k,v in changes.items()}
                output.append(row)
    parent.save(OUT/'PAIRED.json',output)
    def summarize(rows):
        arms = {}
        for k in rows[0]['adjudications']:
            known = [r for r in rows if r['baseline'] is not None and r['adjudications'][k] is not None]
            wins = [r for r in known if not r['baseline'] and r['adjudications'][k]]
            losses = [r for r in known if r['baseline'] and not r['adjudications'][k]]
            arms[k] = dict(triggered=sum(r['flags'][k] for r in rows), paired=len(known), before=sum(r['baseline'] for r in known),
                after=sum(r['adjudications'][k] for r in known), wins=len(wins), losses=len(losses),
                winning_tasks=dict(Counter(r['task'] for r in wins)), losing_tasks=dict(Counter(r['task'] for r in losses)),
                later_tool_feedback_changed=sum(bool(r['changed_feedback'].get(k)) for r in rows))
        return dict(n=len(rows),statuses=dict(Counter(r['status'] for r in rows)),arms=arms)
    total = summarize(output)
    parent.save(OUT/'SCORES.json', dict(total=total, archives={k:summarize([r for r in output if r['archive']==k]) for k in p['sources']},
        new_remote_calls=0, new_agent_dialogues=0, paired_sha256=parent.sha(OUT/'PAIRED.json'),
        predictions_sha256=parent.sha(OUT/'PREDICTIONS.json'), protocol_sha256=parent.sha(OUT/'PROTOCOL.json')))
    print(total,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','predict','grade'))
    {'prepare':prepare, 'predict':predict, 'grade':grade}[cli.parse_args().stage]()

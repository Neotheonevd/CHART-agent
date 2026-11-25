"""Matched native-replay comparison of a predeclared repair check and its mask."""

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

from argus_token_budget import TokenBudget
from draft_rsi.repair_probe import replay_pair
from run_attribution import HERE, load_config
from run_capability_pilot import read, sha
from run_repair import TAU, environment
from run_who184_reader_rsi import ask
import run_who184_relation_rsi as transport
from v28_rsi.additive_io import durable_save as save
from v28_rsi.core import reject_gold


ARMS = ('masked', 'checked')
PROPOSE = """Propose two alternative ordered repairs using only the public
telecom goal, observed initial diagnostics and exposed tools. Return JSON
with parent and child (lists of {requestor,name,arguments}), observable (one
of the existing initial diagnostic keys) and expected (a concrete literal
phrase the diagnostic should show if the relevant failure mechanism is fixed).
Commit to the expected observation before either replay. Prefer small changes
with different predicted effects. An empty plan is allowed. Never invent a
tool or use hidden evaluator criteria."""
SELECT = """Select the best repair after seeing the two actual replays and
the public goal. True means the predicted phrase became newly observable,
false means it was still absent, and unknown means there was no valid test.
Use the public observations and tool errors even when the check is unknown.
Prefer a change with a supported effect that serves the whole user goal.
Return only JSON {"choice":"parent|child|none"}."""


def study_path(name):
    if not re.fullmatch(r'corex_repair_probe_[a-zA-Z0-9_]+', name):
        raise ValueError('Use a unique corex_repair_probe_* study name')
    return HERE / 'studies' / name


def prepare(out, size):
    if not 1 <= size <= 32:
        raise ValueError('Use at most 32 cases for this native repair assay')
    source = HERE / 'studies' / 'repair_full_180_94'
    cohort = source / 'COHORT.json'
    if sha(cohort) != read(source / 'PROTOCOL.json')['cohort_sha256']:
        raise ValueError('Historical repair cohort failed its freeze')
    rows = [row for row in read(cohort) if row['stream_split'] == 'test'][:size]
    if len(rows) != size:
        raise ValueError('Not enough tasks in the frozen evaluation split')
    out.mkdir(exist_ok=False)
    save(out / 'COHORT.json', rows)
    files = [Path(__file__), HERE/'draft_rsi/repair_probe.py', HERE/'run_repair.py',
             HERE/'run_who184_reader_rsi.py', HERE/'run_who184_accumulation.py',
             HERE/'v28_rsi/additive_io.py', HERE.parent/'upgrade_v2/runtime/http_provider.py',
             HERE.parent/'implementation/corex_rsi/tau2_adapter.py',
             TAU/'data/tau2/domains/telecom/tasks.json', TAU/'src/tau2/domains/telecom/environment.py']
    snapshots = out/'code_snapshot'
    snapshots.mkdir()
    for path in files:
        if path.suffix == '.py':
            (snapshots/path.name).write_bytes(path.read_bytes())
    save(out / 'PROTOCOL.json', {'n':size,'arms':list(ARMS),'cohort_sha256':sha(out/'COHORT.json'),
         'code_and_data':{str(path.resolve()):sha(path) for path in files},
         'max_calls_per_arm':2*size,'max_physical_calls':3*size,'max_physical_tokens':125000*size,
         'native_replays_per_case_per_arm':2,
         'scope':'Controlled native telecom state recovery on a frozen historical evaluation slice; not a fresh unseen or full-dialogue test',
         'contrast':'The same generated plan pair, predeclared local prediction and native observations are shared. Only the computed check is masked. Native success is hidden from both selectors.'})


def phrase_check(before, branch, expected):
    after = branch['local_after']
    if not isinstance(before,str) or before.startswith('ERROR:') or after is None:
        return None
    normalize = lambda text: ' '.join(text.casefold().split())
    phrase = normalize(expected)
    if phrase in normalize(before):
        return None
    return phrase in normalize(after)


def run(out):
    protocol = read(out/'PROTOCOL.json')
    if sha(out/'COHORT.json') != protocol['cohort_sha256'] or any(sha(Path(p)) != h for p,h in protocol['code_and_data'].items()):
        raise ValueError('Frozen repair inputs or executable changed')
    policy = TokenBudget(HERE, out)
    start_policy = policy.policy()
    if (start_policy.get('paid_requests_paused') or start_policy.get('formal_paid_batches_paused')
            or datetime.now(timezone.utc) >= datetime.fromisoformat(start_policy['soft_deadline_utc'])):
        raise RuntimeError('No new repair batch during pause or wrap-up')
    with (out/'STARTED.json').open('x',encoding='utf-8') as marker:
        json.dump({'pid':os.getpid(),'deadline_utc':start_policy['deadline_utc'],'no_auto_retry':True},marker)
    load_config()
    if os.environ.get('DEEPSEEK_API_BASE','https://api.deepseek.com').rstrip('/') != 'https://api.deepseek.com':
        raise ValueError('Repair assay is authorized for the configured official DeepSeek API')
    transport.install()
    limits = transport.previous.shared.transport.transport
    limits.MAX_CALLS = protocol['max_physical_calls']
    limits.MAX_TOKENS = protocol['max_physical_tokens']
    gate = transport.install_io_safety()(out/'experiments')

    def stop_reason():
        current = policy.policy()
        if (current.get('paid_requests_paused') or current.get('formal_paid_batches_paused')
                or current['deadline_utc'] != start_policy['deadline_utc']
                or datetime.now(timezone.utc) >= datetime.fromisoformat(current['deadline_utc'])):
            return 'Repair authorization window closed'
        if gate.stop or gate.new_unknowns or gate.reserved:
            return 'Unresolved or stopped repair transport; no automatic retry'
        return None

    def generate(folder, system, payload):
        if reason := stop_reason():
            raise RuntimeError(reason)
        reject_gold(payload)
        return ask(gate,folder,system,payload)

    choices = []
    for row in read(out/'COHORT.json'):
        if reason := stop_reason():
            save(out/'INTERRUPTED.json',{'completed':len(choices),'reason':reason,'choices_so_far':choices})
            return
        ordinal = row['ordinal']
        folder = out/'cases'/str(ordinal)
        selected = dict.fromkeys(ARMS,'none')
        errors = {}
        evidence = None
        baseline_success = False
        try:
            native = environment(row['task_id'])
            initial = native.execute()
            baseline_success = bool(initial['success'])
            diagnostics = initial['public_diagnostics']
            public = {'goal':native.public_instructions,'initial_diagnostics':diagnostics}
            if not baseline_success:
                spec = native.replay_specification()
                proposal = generate(folder/'proposal',PROPOSE,dict(public,tools=spec['tools'],max_changes=spec['max_changes']))
                if not isinstance(proposal,dict) or set(proposal) != {'parent','child','observable','expected'}:
                    raise ValueError('Invalid repair pair envelope')
                if not all(isinstance(proposal[k],list) for k in ('parent','child')):
                    raise ValueError('Repair plans must be ordered action lists')
                expected = proposal['expected']
                if not isinstance(expected,str) or not 4 <= len(expected.strip()) <= 160:
                    raise ValueError('Expected check must name a concrete diagnostic phrase')
                # Use the initialized snapshot for one branch; the second factory call is fresh.
                initial_env = iter((native,))
                def make_environment():
                    return next(initial_env,None) or environment(row['task_id'])
                evidence = replay_pair(make_environment,proposal['parent'],proposal['child'],proposal['observable'])
                evidence['expected'] = expected
                for branch in evidence['branches'].values():
                    branch['local_matches_prediction'] = phrase_check(evidence['local_before'],branch,expected)
                save(folder/'NATIVE_RECEIPT.json',{'baseline_success':baseline_success,'pair':evidence})
                public_receipts = {name:{key:value for key,value in branch.items() if key in ('local_after','error','public_diagnostics','public_tool_results')}
                                   for name,branch in evidence['branches'].items()}
                packet = dict(public,observable=proposal['observable'],expected=expected,
                              plans={key:proposal[key] for key in ('parent','child')},after_replays=public_receipts)
                order = ARMS if len(choices)%2==0 else tuple(reversed(ARMS))
                for arm in order:
                    try:
                        checks = {k:v['local_matches_prediction'] if arm=='checked' else None for k,v in evidence['branches'].items()}
                        result = generate(folder/arm,SELECT,dict(copy.deepcopy(packet),predeclared_check=checks))
                        if not isinstance(result,dict) or result.get('choice') not in ('parent','child','none'):
                            raise ValueError('Invalid frozen repair choice')
                        selected[arm] = result['choice']
                    except Exception as exc:
                        errors[arm] = type(exc).__name__+': '+str(exc)[:150]
        except Exception as exc:
            errors['shared'] = type(exc).__name__+': '+str(exc)[:150]
        receipt = folder/'NATIVE_RECEIPT.json'
        if not receipt.exists():
            save(receipt,{'baseline_success':baseline_success,'pair':evidence})
        choices.append({'ordinal':ordinal,'choices':selected,'errors':errors})
        print('REPAIR_PROBE_PROGRESS',len(choices),protocol['n'],flush=True)
        if reason := stop_reason():
            save(out/'INTERRUPTED.json',{'completed':len(choices),'reason':reason,'choices_so_far':choices})
            return
    save(out/'PREDICTIONS.json',choices)
    save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'PREDICTIONS.json'),
        'native_receipts':{str(row['ordinal']):sha(out/'cases'/str(row['ordinal'])/'NATIVE_RECEIPT.json') for row in choices}})
    score(out)


def score(out):
    freeze = read(out/'PREDICTIONS_FROZEN.json')
    if sha(out/'PREDICTIONS.json') != freeze['sha256']:
        raise ValueError('Repair predictions changed after freeze')
    predictions = read(out/'PREDICTIONS.json')
    protocol = read(out/'PROTOCOL.json')
    if len(predictions) != protocol['n']:
        raise ValueError('Missing cases in repair predictions')
    counts = {arm:Counter() for arm in ARMS}
    wins = losses = 0
    native = Counter()
    for row in predictions:
        path = out/'cases'/str(row['ordinal'])/'NATIVE_RECEIPT.json'
        if sha(path) != freeze['native_receipts'][str(row['ordinal'])]:
            raise ValueError('Native repair receipt changed after freeze')
        receipt = read(path)
        pair = receipt['pair']
        native['initially_successful'] += receipt['baseline_success']
        native['paired_replays'] += pair is not None
        if pair is not None:
            branches = list(pair['branches'].values())
            native['both_real_replays'] += all(branch['replays']==1 for branch in branches)
            native['check_disagrees'] += {branch['local_matches_prediction'] for branch in branches} == {True,False}
            native['terminal_outcomes_differ'] += bool(pair['terminal_delta'])
            native['any_successful_plan'] += any(branch['terminal_success'] for branch in branches)
        outcome = {}
        for arm, choice in row['choices'].items():
            branch = pair['branches'][choice] if pair is not None and choice!='none' else None
            outcome[arm] = branch['terminal_success'] if branch is not None else receipt['baseline_success']
            counts[arm]['terminal_success'] += outcome[arm]
            counts[arm]['initial_failure_recovered'] += outcome[arm] and not receipt['baseline_success']
            counts[arm]['error_cases'] += arm in row['errors'] or 'shared' in row['errors'] or bool(branch and branch['error'])
        wins += outcome['checked'] and not outcome['masked']
        losses += outcome['masked'] and not outcome['checked']
    report = {'n':protocol['n'],'scope':protocol['scope'],'arms':counts,'paired_wins':wins,'paired_losses':losses,'native':native,
              'ledger':read(out/'experiments/GLOBAL_LEDGER.json')}
    save(out/'RESULTS.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','score'))
    parser.add_argument('--study',required=True)
    parser.add_argument('--size',type=int,default=32)
    options=parser.parse_args()
    out=study_path(options.study)
    if options.stage=='prepare': prepare(out,options.size)
    elif options.stage=='run': run(out)
    else: score(out)

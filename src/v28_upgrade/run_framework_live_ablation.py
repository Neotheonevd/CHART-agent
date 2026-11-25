"""Fresh, budgeted attribution ablations on the historical 32 or full Who&When 184."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from math import comb
import os
from pathlib import Path

from draft_rsi import relation_experiment as runtime
from draft_rsi.framework import FrameworkTrial
from run_attribution import HTTPConfig, HTTPDiagnosisProvider, load_config
from run_framework_ablation import ARMS as ALL_ARMS, ARCHIVE, CHAMPION, HERE
from run_skill_stream import StreamGate
import run_who184_accumulation as transport
from v28_rsi.additive_io import durable_save as save
from v28_rsi.benchmarks import who_public
from v28_rsi.pooled_http import install

read, sha = transport.read, transport.sha
ARMS = {name: settings for name, settings in ALL_ARMS.items() if name != 'no_rsi'}
SLOT_CAP = 3
CASE_CAP = 200_000
ARM_CAP = 1_800_000
PILOT = HERE / 'studies/framework_live_32_20261110'
FULL_COHORT = HERE / 'studies/who184_relation_rsi_104'
PRIOR_FULL = HERE / 'studies/framework_live_184_20261110'
MODEL = 'deepseek-flash'
ENDPOINT = 'https://api.deepseek.com'
SESSION = HERE / 'RESEARCH_SESSION_2026-11-05.json'
CODE = ('run_framework_live_ablation.py', 'run_framework_ablation.py', 'run_attribution.py',
        'run_who184_accumulation.py', 'run_who184_guarded.py', 'run_skill_stream.py',
        'run_executable_skill_trial.py', 'run_who184_reader_rsi.py', 'run_who184_dispute_rsi.py',
        'draft_rsi/framework.py', 'draft_rsi/relation_experiment.py', 'draft_rsi/relation_revision.py',
        'draft_rsi/probe_skill.py', 'draft_rsi/source_actions.py', 'draft_rsi/reader_relation.py',
        'draft_rsi/disputed_fact.py', 'v28_rsi/additive_io.py', 'v28_rsi/pooled_http.py',
        'v28_rsi/core.py', 'v28_rsi/benchmarks.py', '../upgrade_v2/runtime/http_provider.py',
        '../upgrade_v2/runtime/corex_runtime.py')


def arm_cap(n):
    return ARM_CAP * n // 32


def prepare(out, *, full=False):
    protocol = read(ARCHIVE / 'PAIRED_PROTOCOL.json')
    best = read(CHAMPION)['stronger_historical_v28_reference']
    assert best['scores']['joint'] == 76
    selected = list(protocol['cases'])
    initial = [row['case'] for row in selected]
    assert len(initial) == len(set(initial)) == 32
    parent_pins = {}
    prior_full_pin = None
    if full:
        parent_pins = read(PILOT / 'FROZEN.json')
        assert all(sha(PILOT / name) == pin for name, pin in parent_pins.items())
        pilot = read(PILOT / 'PROTOCOL.json')
        assert pilot['arms'] == ARMS and pilot['seed_source'] == ARCHIVE.name
        assert pilot['best_file_sha256'] == sha(CHAMPION)
        assert initial == [row['case'] for row in read(PILOT / 'COHORT_PUBLIC.json')]
        assert sha(PILOT / 'SEED.json') == pilot['inputs']['SEED.json']
        # Inherit the pilot cohort and seed, while pinning this revision separately.
        assert all(sha(PILOT / 'code_snapshot' / (HERE / name).resolve().relative_to(HERE.parent)) == pin
                   for name, pin in pilot['code'].items())
        prior_full_pin = read(PRIOR_FULL / 'FROZEN.json')['PREDICTIONS.json']
        assert sha(PRIOR_FULL / 'PREDICTIONS.json') == prior_full_pin
        prior = read(FULL_COHORT / 'PROTOCOL.json')
        assert all(sha(FULL_COHORT / name) == pin for name, pin in prior['inputs'].items())
        all_rows = read(FULL_COHORT / 'COHORT.json')
        assert len(all_rows) == len({row['case'] for row in all_rows}) == 184
        assert set(best['decisions']) == {row['case'] for row in all_rows}
        evaluation = set(read(FULL_COHORT / 'SPLIT.json')['evaluation'])
        remainder = [row for row in all_rows if row['case'] not in initial]
        assert len(remainder) == 152 and {row['case'] for row in remainder} == evaluation
        selected.extend(remainder)
    out.mkdir(parents=True)
    rows, scorer_rows = [], []
    for index, row in enumerate(selected):
        original = Path(row['source_path'])
        assert sha(original) == row['source_sha256']
        public = who_public(original)
        relative = f'public/{index:02d}.json'
        save(out / relative, {'question': public['question'], 'ground_truth': public['reference_task_answer'],
                              'history': public['history']})
        rows.append({'case': row['case'], 'source_path': relative, 'request': row['request'],
                     'incumbent': best['decisions'][row['case']]})
        scorer_rows.append({'case': row['case'], 'path': str(original), 'sha256': row['source_sha256']})
    save(out / 'COHORT_PUBLIC.json', rows)
    save(out / 'SCORER_SOURCES.json', scorer_rows)
    save(out / 'SEED.json', read(PILOT / 'SEED.json') if full else protocol['skill'])
    code_pins = {}
    for name in CODE:
        path = (HERE / name).resolve()
        dest = out / 'code_snapshot' / path.relative_to(HERE.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        code_pins[name] = sha(path)
    save(out / 'PROTOCOL.json', {
        'arms': ARMS, 'n': len(rows), 'best_frozen_reference': best['source'],
        'best_full184_joint': 76, 'best_file_sha256': sha(CHAMPION), 'seed_source': ARCHIVE.name,
        'cohort_scope': ('All 184 in one chronological policy stream. Original development32 first, then historical evaluation152 in frozen cohort order. No score feedback during either segment.'
                         if full else 'Same historical development 32 in the previous offline comparison, in frozen order.'),
        'parent_pilot_seals': parent_pins,
        'prior_full_predictions_sha256': prior_full_pin,
        'score_splits': {'development32': initial, **({'remaining152': [row['case'] for row in remainder]} if full else {})},
        'code': code_pins, 'inputs': {path.relative_to(out).as_posix(): sha(path)
            for path in [out / 'COHORT_PUBLIC.json', out / 'SCORER_SOURCES.json', out / 'SEED.json',
                         *sorted((out / 'public').glob('*.json'))]},
        'model': MODEL, 'endpoint': ENDPOINT, 'per_case_arm': {'calls': SLOT_CAP, 'read_slots': 2, 'tokens': CASE_CAP},
        'per_arm': {'calls': SLOT_CAP * len(rows), 'tokens': arm_cap(len(rows))},
        'batch': {'calls': SLOT_CAP * len(rows) * len(ARMS), 'tokens': arm_cap(len(rows)) * len(ARMS)},
        'cache': 'Empty at start. Exact identical requests share a newly obtained response within this batch and are charged in full to every arm. No archived responses.',
        'contrast_control': 'Same hypotheses, reader actions, quotes and independent checks as full. Final v28 adjudicator gets the same source cards and reads with the extra prediction contrast and its decision gate removed.',
        'component_updates': 'A draft replaces the follow-up only after four later same-kind checks, with at least two independently separating child-only reads and no parent-only win. Checks use the existing two read slots and one judge call.',
        'no_new_evidence': 'Every reachable case requests a fresh final adjudication. No dispute or no read preserves the common incumbent. A mandatory request or final schema failure counts as wrong.',
        'metrics': 'Paired Agent, Step, and primary Joint. All cases count. Attribution labels opened only after sealing predictions and lineages.'})
    print(f'FROZEN {out.name} cases={len(rows)} arms={len(ARMS)}', flush=True)


class CaseGate:
    def __init__(self, gate, spend, arm_tokens=ARM_CAP):
        self.gate = gate
        self.spend = spend
        self.arm_tokens = arm_tokens
        self.stages = Counter()
        self.receipts = []
        self.tokens = 0
        self.failed = False

    def generate(self, folder, request, output=4096):
        stage = folder.name
        if self.failed:
            raise RuntimeError('Prior mandatory stage failed in this case')
        self.stages[stage] += 1
        dry = HTTPDiagnosisProvider(HTTPConfig(model=MODEL, max_output_tokens=output))
        _, reserve = dry.prepare(request)
        try:
            if self.stages.total() > SLOT_CAP or self.tokens + reserve > CASE_CAP or self.spend['tokens'] + reserve > self.arm_tokens:
                raise RuntimeError('Frozen logical case or arm budget exhausted')
            result = self.gate.generate(folder, request, output=output)
        except Exception:
            self.failed = True
            raise
        finally:
            if (folder / 'api.json').is_file() or (folder / 'CACHE.json').is_file():
                receipt = self.gate.accounting(folder)
                charged = receipt.get('logical_tokens', 0) + receipt.get('unknown_reserved_tokens', 0)
                self.tokens += charged
                self.spend['tokens'] += charged
                self.receipts.append({'stage': stage, 'tokens': charged,
                                      'physical_calls': receipt.get('physical_calls', 0),
                                      'cache': (folder / 'CACHE.json').is_file()})
        return result


def execute(out):
    protocol = read(out / 'PROTOCOL.json')
    assert protocol['arms'] == ARMS and protocol['model'] == MODEL and protocol['endpoint'] == ENDPOINT
    assert protocol['per_arm'] == {'calls': SLOT_CAP * protocol['n'], 'tokens': arm_cap(protocol['n'])}
    assert protocol['batch'] == {name: limit * len(ARMS) for name, limit in protocol['per_arm'].items()}
    assert all(sha(out / name) == pin for name, pin in protocol['inputs'].items())
    assert all(sha(HERE / name) == pin for name, pin in protocol['code'].items())
    assert sha(CHAMPION) == protocol['best_file_sha256']
    state = read(SESSION)
    if state.get('active_paid_run') is not None or not state.get('no_active_paid_queue'):
        raise RuntimeError('Another evaluation queue is registered')
    load_config()
    if (os.environ.get('DEEPSEEK_MODEL', MODEL) != MODEL or
            os.environ.get('DEEPSEEK_API_BASE', ENDPOINT).rstrip('/') != ENDPOINT or not os.environ.get('DEEPSEEK_API_KEY')):
        raise RuntimeError('Expected the configured official DeepSeek endpoint, model and credential')
    with (out / 'STARTED.json').open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'utc': datetime.now(timezone.utc).isoformat()}, stream)
    save(SESSION, dict(state, active_paid_run=out.name, no_active_paid_queue=False))
    try:
        run(out, protocol)
    finally:
        current = read(SESSION)
        if current.get('active_paid_run') == out.name:
            save(SESSION, dict(current, active_paid_run=None, no_active_paid_queue=True))


def run(out, protocol):
    install()
    transport.MAX_CALLS = protocol['batch']['calls']
    transport.MAX_TOKENS = protocol['batch']['tokens']
    # The legacy gate starts with an empty response bank and scans persisted UNKNOWN hashes.
    gate = StreamGate(out)
    rows = read(out / 'COHORT_PUBLIC.json')
    seed = read(out / 'SEED.json')
    trials = {arm: FrameworkTrial('evolving', {'skill': seed, 'framework': switches,
        'probe_evidence': True, 'schedule_reads': True}) for arm, switches in ARMS.items()}
    for trial in trials.values():
        trial.update_after = frozenset()
        trial.live_ablation = True
    spend = {arm: {'tokens': 0} for arm in ARMS}
    predictions = {arm: [] for arm in ARMS}

    def case(arm, index, row):
        folder = out / 'arms' / arm / f'{index:02d}'
        wrapped = CaseGate(gate, spend[arm], protocol['per_arm']['tokens'])
        result = runtime.run_case(folder, wrapped, dict(row, source_path=out / row['source_path']),
                                  seed, judge='always', trial=trials[arm])
        valid = not wrapped.failed and bool(result.get('comparison_decision'))
        if not valid:
            result['decision'] = None
        result.update(response_slots=dict(wrapped.stages), charges=wrapped.receipts, valid=valid)
        save(folder / 'PREDICTION.json', result)
        return result

    with ThreadPoolExecutor(max_workers=4) as workers:
        for index, row in enumerate(rows):
            pending = {arm: workers.submit(case, arm, index, row) for arm in ARMS}
            for arm, future in pending.items():
                predictions[arm].append(future.result())
            states = {arm: trial.export() for arm, trial in trials.items()}
            save(out / 'PROGRESS.json', {'completed': index + 1, 'n': len(rows), 'physical_calls': gate.calls,
                'known_tokens': gate.tokens, 'reserved_tokens': gate.reserved, 'stopped': gate.stop,
                'valid': {arm: sum(item['valid'] for item in items) for arm, items in predictions.items()}})
            save(out / 'LINEAGE_PROGRESS.json', states)
            print(f'FRESH {index+1}/{len(rows)} physical={gate.calls} tokens={gate.tokens} reserved={gate.reserved}', flush=True)
    predictions['champion'] = [{'case': row['case'], 'decision': row['incumbent'], 'valid': True} for row in rows]
    if protocol.get('prior_full_predictions_sha256'):
        assert sha(PRIOR_FULL / 'PREDICTIONS.json') == protocol['prior_full_predictions_sha256']
        prior_full = {row['case']: row for row in read(PRIOR_FULL / 'PREDICTIONS.json')['full']}
        assert set(prior_full) == {row['case'] for row in rows}
        predictions['prior_full'] = [{key: prior_full[row['case']][key] for key in ('case', 'decision', 'valid')}
                                     for row in rows]
    save(out / 'PREDICTIONS.json', predictions)
    save(out / 'LINEAGE.json', states)
    save(out / 'FROZEN.json', {name: sha(out / name) for name in ('PROTOCOL.json', 'PREDICTIONS.json', 'LINEAGE.json')})
    result = score(out)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def score(out):
    for name, pin in read(out / 'FROZEN.json').items():
        assert sha(out / name) == pin
    protocol = read(out / 'PROTOCOL.json')
    assert sha(out / 'SCORER_SOURCES.json') == protocol['inputs']['SCORER_SOURCES.json']
    sources = read(out / 'SCORER_SOURCES.json')
    assert all(sha(row['path']) == row['sha256'] for row in sources)
    labels = [read(row['path']) for row in sources]
    predictions = read(out / 'PREDICTIONS.json')
    states = read(out / 'LINEAGE.json')
    full = None
    results = {}
    correctness = {}
    for arm, rows in predictions.items():
        assert len(rows) == protocol['n'] and [row['case'] for row in rows] == [row['case'] for row in sources]
        correct = []
        for row, gold in zip(rows, labels, strict=True):
            choice = row['decision'] or {}
            agent = choice.get('agent') == gold['mistake_agent']
            step = str(choice.get('step')) == str(gold['mistake_step'])
            correct.append((agent, step, agent and step))
        correctness[arm] = correct
        if arm == 'full':
            full = correct
        metrics = {}
        for metric, f, o in zip(('agent', 'step', 'joint'), zip(*full), zip(*correct), strict=True):
            wins = sum(a and not b for a, b in zip(f, o, strict=True))
            losses = sum(b and not a for a, b in zip(f, o, strict=True))
            discordant = wins + losses
            metrics[metric] = {'correct': sum(o), 'full_wins': wins, 'full_losses': losses,
                'ties': len(rows)-discordant, 'mcnemar_exact_two_sided_p': min(1.0,
                    2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)}
        execution = states.get(arm, {}).get('execution', [])
        charges = [receipt for row in rows for receipt in row.get('charges', [])]
        results[arm] = {'metrics': metrics, 'valid': sum(row['valid'] for row in rows),
            'response_slots': dict(sum((Counter(row.get('response_slots', {})) for row in rows), Counter())),
            'charged_tokens': sum(entry['tokens'] for entry in charges),
            'read_slots': sum(row.get('dispatch', {}).get('attempted_reads', 0) for row in rows),
            'independent_separations': sum(item['independent_separation'] for item in execution),
            'skill_updates': states.get(arm, {}).get('updates_activated', 0),
            'later_cases_testing_draft': sum(item.get('draft_action_tested', False) for item in execution),
            'later_cases_using_new_action': sum(item['updated_action_executed'] for item in execution),
            'new_candidate_steps': sum('new_candidate_step' in row for row in rows),
            'planner_reorders': sum(item['planner_reordered'] for item in execution),
            'decision_changes_from_incumbent': sum(bool(a['decision']) and
                (a['decision']['agent'], a['decision']['step']) != (b['decision']['agent'], b['decision']['step'])
                for a, b in zip(rows, predictions['champion'], strict=True))}
    positions = {row['case']: index for index, row in enumerate(sources)}
    split_results = {}
    split_cases = protocol.get('score_splits', {})
    if protocol['n'] == 184:
        split_cases = dict(split_cases,
            hand_crafted=[case for case in positions if case.startswith('Hand-Crafted-')],
            algorithm_generated=[case for case in positions if case.startswith('Algorithm-Generated-')],
            without_pilot_gain_case=[case for case in positions if case != 'Algorithm-Generated-112'])
        assert results['champion']['metrics']['joint']['correct'] == protocol['best_full184_joint']
    for split, cases in split_cases.items():
        indices = [positions[case] for case in cases]
        split_arms = {}
        for arm, correct in correctness.items():
            metrics = {}
            for col, name in enumerate(('agent', 'step', 'joint')):
                pairs = [(full[i][col], correct[i][col]) for i in indices]
                wins = pairs.count((True, False))
                losses = pairs.count((False, True))
                metrics[name] = {'correct': sum(b for _, b in pairs), 'full_wins': wins,
                    'full_losses': losses, 'ties': len(indices) - wins - losses}
            split_arms[arm] = {'metrics': metrics, 'valid': sum(predictions[arm][i]['valid'] for i in indices)}
        split_results[split] = {'n': len(indices), 'arms': split_arms}
    report = {'n': protocol['n'], 'scope': protocol['cohort_scope'],
              'ledger': read(out / 'GLOBAL_LEDGER.json'), 'arms': results, 'splits': split_results}
    save(out / 'RESULTS.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'prepare-full', 'execute', 'score'))
    parser.add_argument('study')
    args = parser.parse_args()
    out = transport.study(args.study)
    if args.stage in ('prepare', 'prepare-full'):
        prepare(out, full=args.stage == 'prepare-full')
    else:
        {'execute': execute, 'score': score}[args.stage](out)

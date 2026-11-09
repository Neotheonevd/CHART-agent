"""One-call evidence-contrast attribution with a sealed original-v28 control."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import run_three_capability_trial as shared
from run_attribution import HERE, HTTPConfig, HTTPDiagnosisProvider, load_config
from run_capability_pilot import read, sha, study
from v28_rsi.additive_io import durable_save as save, install_io_safety
from v28_rsi.core import V28Checkpoint, digest
from v28_rsi.discriminating_feedback import source_contrast_receipt
from v28_rsi.pooled_http import install

N = 184
TOKEN_CAP = 6000000
OUTPUT_CAP = 4096
SOURCE = 'who184_guarded_60'
RUN = 'who184_evidence_95'
REPAIR = 'repair_full_180_94'
CONTRAST = """
EVIDENCE-CONTRAST PROTOCOL. Use the original task, candidates and source as above.
First draft your best ordinary v28 decision as incumbent. Then choose the strongest
alternative with a different agent or source step. Before deciding whether to revise,
name a single responsibility-relevant observable and state what each explanation
predicts about it, in A=incumbent, B=challenger order. Look for an exact source
passage that positively supports one prediction and contradicts the other. Mere
silence, a repeated mention, or an unrelated fact cannot establish that contrast.
Prefer a passage that distinguishes authoring or endorsing an error from transmitting,
attempting recovery, or reacting to it. Check whether a later error is independent.
If the evidence does not separate the explanations, retain the incumbent.
This replaces only the top-level JSON envelope; each decision still has the five
original v28 fields. Return exactly one JSON object:
{"incumbent": <v28 decision>, "challenger": <v28 decision or null>,
 "contrast": null or {"observable": "<same concrete observable>",
 "predictions": ["<A predicts>", "<B predicts>"], "steps": [<one or two original integers>],
 "verdict": "A|B|inconclusive", "direct_conflict": true or false,
 "predictions_follow_hypotheses": true or false, "same_observable": true or false,
 "relevant_to_responsibility": true or false,
 "citations": [{"evidence_id":"<existing evidence id>"} or
               {"card_id":"<existing card id>","quote":"<short exact original substring>"}],
 "reason":"<brief explanation of which prediction the passage rules out>"}}.
Keep both decisions and the contrast brief. Never invent evidence to justify revision.
"""


def contrast_request(original):
    request = copy.deepcopy(original)
    request['messages'][0]['content'] += CONTRAST
    return request


def decide(checkpoint, raw):
    incumbent = checkpoint.validate_decision(raw['incumbent'], require_quote=False)
    contrast = raw.get('contrast')
    if not isinstance(contrast, dict) or contrast.get('verdict') != 'B':
        return incumbent, 'retained_no_challenger_support', None
    try:
        challenger = checkpoint.validate_decision(raw['challenger'], require_quote=True)
        if (incumbent['agent'], incumbent['step']) == (challenger['agent'], challenger['step']):
            raise ValueError('Identical attribution')
        observable, predictions, steps = (contrast[k] for k in ('observable', 'predictions', 'steps'))
        if not (isinstance(predictions, list) and len(predictions) == 2
                and all(isinstance(v, str) and 0 < len(v.strip()) <= 600 for v in [observable, *predictions])
                and predictions[0].strip().casefold() != predictions[1].strip().casefold()
                and isinstance(steps, list) and 1 <= len(steps) <= 2
                and all(type(step) is int for step in steps)):
            raise ValueError('Contrast is not a bounded comparison')
        test = {'cards': [incumbent['selected_candidate_id'], challenger['selected_candidate_id']],
            'observable': observable, 'predictions': predictions, 'steps': steps}
        receipt = source_contrast_receipt(checkpoint, test, contrast)
    except (KeyError, TypeError, ValueError) as exc:
        return incumbent, 'retained_invalid_contrast', {'error': str(exc)}
    if receipt['status'] != 'source_supported_contrast':
        return incumbent, 'retained_unverified_contrast', receipt
    return challenger, 'accepted_contrast', receipt


def prepare():
    out = study(RUN)
    source = study(SOURCE)
    predictions = source / 'PRIMARY_PREDICTIONS.json'
    assert read(source / 'PREDICTIONS_FROZEN.json')['primary_sha256'] == sha(predictions)
    baseline = read(predictions)['fresh_v28']
    catalog = read(source / 'COHORT.json')
    assert len(catalog) == len(baseline) == N
    dry = HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=OUTPUT_CAP))
    rows, control = [], {}
    for row in catalog:
        old = baseline[row['case']]
        request = old['request']
        assert request == row['request']
        body, old_reservation = dry.prepare(request)
        assert old['accounting']['request_hash'] == digest(body)
        checkpoint = V28Checkpoint(row['case'], request)
        checkpoint.validate_decision(old['decision'], require_quote=False)
        candidate = contrast_request(request)
        _, reservation = dry.prepare(candidate)
        rows.append({'case': row['case'], 'source_path': row['public_path'],
            'source_sha256': row['input_sha256'], 'request': request,
            'matched_per_case_token_ceiling': max(reservation, old_reservation)})
        control[row['case']] = {'decision': old['decision'], 'tokens': old['accounting']['logical_tokens'],
            'request_hash': old['accounting']['request_hash']}
    out.mkdir()
    code = [Path(__file__), HERE / 'run_who184_accumulation.py', HERE / 'run_who184_guarded.py',
        HERE / 'run_attribution.py', HERE / 'run_three_capability_trial.py',
        HERE / 'run_skill_stream.py', HERE / 'run_executable_skill_trial.py', HERE / 'run_capability_pilot.py',
        *sorted((HERE / 'v28_rsi').rglob('*.py')),
        HERE.parent / 'upgrade_v2/runtime/http_provider.py', HERE.parent / 'upgrade_v2/runtime/corex_runtime.py']
    for path in code:
        dest = out / 'code_snapshot' / path.relative_to(HERE.parent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    save(out / 'COHORT.json', rows)
    save(out / 'BASELINE.json', control)
    save(out / 'PROTOCOL.json', {'n': N, 'source_run': SOURCE, 'source_seal': sha(predictions),
        'predecessor': REPAIR, 'code': {str(p.relative_to(HERE.parent)): sha(p) for p in code},
        'cohort_sha256': sha(out / 'COHORT.json'), 'baseline_sha256': sha(out / 'BASELINE.json'),
        'model': 'deepseek-flash', 'max_output_tokens': OUTPUT_CAP, 'calls_per_case_per_arm': 1,
        'max_new_calls': N, 'max_new_tokens': TOKEN_CAP,
        'budget': 'Same source, model, output cap and per-case reservation ceiling. Original control calls logically charged; actual input/output tokens reported.',
        'method': 'One call drafts and contrasts two explanations. Host checks exact source anchors and retains incumbent unless challenger passes. Semantic assessment is within the same model call.',
        'scope': 'Historical local full184; no learning from labels; predictions sealed before scoring. The attribution result tests evidence contrast, not repair or recursive updating.'})
    save(out / 'STATUS.json', {'stage': 'prepared', 'completed': 0, 'n': N})


def evaluate_case(out, gate, row):
    folder = out / 'cases' / digest({'case': row['case']})[:16]
    request = contrast_request(row['request'])
    model = shared.Model(gate, folder / 'model', calls=1, token_cap=row['matched_per_case_token_ceiling'])
    result = {'case': row['case'], 'decision': None}
    try:
        raw = model.generate(request)
        result['decision'], result['outcome'], result['contrast_receipt'] = decide(
            V28Checkpoint(row['case'], row['request']), raw)
        result['own_incumbent'] = raw['incumbent']
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc)[:1000])
    result.update(calls=model.calls, tokens=model.used_tokens, reserved_tokens=model.unknown_reserved_tokens)
    save(folder / 'PREDICTION.json', result)
    return result


def score(rows, baseline, predictions):
    arms = ('v28', 'own_incumbent', 'evidence_contrast')
    names = ('agent', 'step', 'joint')
    counts = {a: dict.fromkeys((*names, 'failed'), 0) for a in arms}
    paired = {a: {m: {'gained': [], 'lost': []} for m in names} for a in ('v28', 'own_incumbent')}
    for row, prediction in zip(rows, predictions, strict=True):
        key = row['case']
        truth = read(row['source_path'])
        values = {}
        for arm, decision in zip(arms, (baseline[key]['decision'], prediction.get('own_incumbent'),
                prediction['decision']), strict=True):
            agent = bool(decision and decision['agent'] == truth['mistake_agent'])
            step = bool(decision and str(decision['step']) == str(truth['mistake_step']))
            values[arm] = (agent, step, agent and step)
            for name, value in zip((*names, 'failed'), (*values[arm], decision is None), strict=True):
                counts[arm][name] += value
        for arm, metrics in paired.items():
            for index, name in enumerate(names):
                before, after = values[arm][index], values['evidence_contrast'][index]
                if before != after:
                    metrics[name]['gained' if after else 'lost'].append(key)
    return counts, paired


def execute():
    out = study(RUN)
    protocol = read(out / 'PROTOCOL.json')
    for name in ('COHORT', 'BASELINE'):
        assert sha(out / (name + '.json')) == protocol[name.lower() + '_sha256']
    for path, pin in protocol['code'].items():
        assert sha(HERE.parent / path) == pin
    rows, baseline = read(out / 'COHORT.json'), read(out / 'BASELINE.json')
    for row in rows:
        assert sha(row['source_path']) == row['source_sha256']
    session_path = HERE / 'RESEARCH_SESSION_2026-11-05.json'
    assert read(session_path).get('active_paid_run') is None
    repair = study(REPAIR)
    repair_result = read(repair / 'RESULTS.json')
    assert read(repair / 'STATUS.json')['completed'] == 180
    assert not any(repair_result['budget_interrupted'].values())
    assert read(repair / 'PREDICTIONS_FROZEN.json')['sha256'] == sha(repair / 'PREDICTIONS.json')
    save(out / 'REPAIR_HANDOFF.json', {'source': REPAIR, 'frozen_test': repair_result['by_split']['test'],
        'prediction_sha256': sha(repair / 'PREDICTIONS.json')})
    load_config()
    assert os.environ.get('DEEPSEEK_API_BASE', 'https://api.deepseek.com').rstrip('/') == 'https://api.deepseek.com'
    assert os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash') == protocol['model']
    with (out / 'STARTED.json').open('x', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'no_auto_restart': True}, handle)
    save(session_path, dict(read(session_path), active_paid_run=RUN, no_active_paid_queue=False))
    try:
        install()
        shared.transport.transport.MAX_CALLS = protocol['max_new_calls']
        shared.transport.transport.MAX_TOKENS = protocol['max_new_tokens']
        gate = install_io_safety()(out)
        predictions = []
        with ThreadPoolExecutor(max_workers=2) as workers:
            for start in range(0, N, 8):
                predictions.extend(workers.map(lambda row: evaluate_case(out, gate, row), rows[start:start + 8]))
                save(out / 'PREDICTIONS_PARTIAL.json', predictions)
                save(out / 'STATUS.json', {'stage': 'running', 'completed': len(predictions), 'n': N})
                print('WHO184_EVIDENCE', len(predictions), N, gate.calls, gate.tokens, flush=True)
        save(out / 'PREDICTIONS.json', predictions)
        save(out / 'PREDICTIONS_FROZEN.json', {'sha256': sha(out / 'PREDICTIONS.json'),
            'control_sha256': sha(out / 'BASELINE.json')})
        counts, paired = score(rows, baseline, predictions)
        save(out / 'RESULTS.json', {'n': N, 'scores': counts, 'paired': paired,
            'accepted_contrasts': sum(r.get('outcome') == 'accepted_contrast' for r in predictions),
            'logical_v28_tokens': sum(r['tokens'] for r in baseline.values()),
            'new_ledger': read(out / 'GLOBAL_LEDGER.json'), 'batch_stop': gate.stop})
        save(out / 'STATUS.json', {'stage': 'complete', 'completed': N, 'n': N, 'batch_stop': gate.stop})
    except BaseException as exc:
        save(out / 'STATUS.json', {'stage': 'worker_failed', 'error': str(exc)})
        raise
    finally:
        save(session_path, dict(read(session_path), active_paid_run=None, no_active_paid_queue=True))


def queue():
    out = study(RUN)
    repair = study(REPAIR)
    session_path = HERE / 'RESEARCH_SESSION_2026-11-05.json'
    with (out / 'QUEUE_STARTED.json').open('x', encoding='utf-8') as handle:
        json.dump({'pid': os.getpid(), 'no_auto_restart': True}, handle)
    status = out / 'QUEUE_STATUS.json'
    save(status, {'stage': 'waiting_for_repair', 'predecessor': REPAIR, 'n': N})
    try:
        while True:
            prior = read(repair / 'QUEUE_STATUS.json')
            if prior['stage'] == 'failed':
                raise RuntimeError('Repair comparison failed; attribution has not dispatched')
            if prior['stage'] == 'complete' and read(session_path).get('active_paid_run') is None:
                break
            time.sleep(30)
        save(status, {'stage': 'dispatching', 'n': N})
        execute()
        save(status, {'stage': 'complete', 'n': N})
    except BaseException as exc:
        save(status, {'stage': 'failed', 'error': str(exc), 'no_auto_restart': True})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'queue'))
    if parser.parse_args().stage == 'prepare':
        prepare()
    else:
        queue()

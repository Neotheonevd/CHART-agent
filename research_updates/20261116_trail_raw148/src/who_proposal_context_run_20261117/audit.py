"""Check raw receipts and replay both source algorithms before label scoring."""
from study import *
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from unittest.mock import patch
import importlib.util
import io
import socket
import tempfile


class InvalidComplete(Exception):
    pass


def normalized(value):
    return {k: v for k, v in value.items() if k not in ('charges', 'valid')}


def audit(out):
    p, rows, bank, manifest = verify(out)
    summary = load(out / 'SUMMARY.json')
    assert summary['processed'] == 184 and not summary['stopped'] and not summary['unknown_reserved_tokens']
    for name, pin in load(out / 'FROZEN.json').items():
        assert sha(out / name) == pin
    predictions = load(out / 'PREDICTIONS.json')
    assert set(predictions) == {row['case'] for row in rows}
    rt, inspected, origins = build(), {}, {}
    provider = rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048))

    def inspect(folder, seen=()):
        folder = folder.resolve()
        assert folder.is_relative_to(ROOT / 'runs') and folder not in seen
        if folder in inspected:
            return inspected[folder]
        request = load(folder / 'REQUEST.json')
        body, reserved = provider.prepare(request)
        key = digest(body)
        raw = load(folder / 'RESULT.json') if (folder / 'RESULT.json').exists() else None
        if (folder / 'CACHE.json').exists():
            cache = load(folder / 'CACHE.json')
            assert cache['request_hash'] == key
            source = Path(cache['reused_from'])
            source = source if source.is_absolute() else out / source
            assert request_hash(rt, load(source / 'REQUEST.json')) == key
            original, tokens, origin = inspect(source, (*seen, folder))
            assert original == raw and tokens == cache['logical_tokens']
        else:
            journal = load(folder / 'api.json')
            assert journal['calls'] == len(journal['receipts']) == 1 and not journal['unknown_reserved_tokens']
            receipt = journal['receipts'][0]
            assert receipt['status'] == 'COMPLETE' and not receipt.get('budget_overrun')
            assert receipt['request_hash'] == key and receipt['reserved_tokens'] == reserved
            wire = folder / receipt['wire_response_file']
            assert sha(wire) == receipt['response_sha256']
            response = load(wire)
            assert response['usage'] == receipt['usage'] and response['model'] == 'deepseek-flash'
            if raw is not None:
                assert json.loads(response['choices'][0]['message']['content']) == raw and digest(raw) == receipt['parsed_response_hash']
            else:
                assert receipt.get('output_valid') is False
                try:
                    json.loads(response['choices'][0]['message']['content'])
                except json.JSONDecodeError:
                    pass
                else:
                    raise AssertionError('Completed-invalid response unexpectedly parses')
            tokens, origin = receipt['usage']['total_tokens'], folder
            assert journal['used_tokens'] == tokens
            origins[str(folder)] = dict(key=key, tokens=tokens, response_sha256=receipt['response_sha256'], parsed=raw is not None)
        inspected[folder] = (raw, tokens, Path(origin))
        return inspected[folder]

    requests, consumed, calls, tokens = {}, [], Counter(), Counter()
    for row in rows:
        case = row['case']
        assert set(predictions[case]) == set(ARMS)
        for arm in ARMS:
            value = predictions[case][arm]
            if row['invalid_frozen_seed']:
                assert value['status'] == 'frozen_invalid_seed' and value['decision'] is None and not value['charges']
                continue
            assert value['valid'] or value['status'] == 'completed_invalid'
            assert len(value['charges']) <= 3
            used = 0
            for i, charge in enumerate(value['charges']):
                assert charge['stage'] == STAGES[i]
                folder = out / 'cases' / case / arm / charge['stage']
                raw, cost, origin = inspect(folder)
                req = load(folder / 'REQUEST.json')
                body, reserve = provider.prepare(req)
                key = digest(body)
                mode = dispatch_mode(case, arm, charge['stage'], key, manifest)
                if mode == 'cache':
                    assert not origin.is_relative_to(out), 'Frozen controls cannot become new samples'
                assert used + reserve <= 200000 and charge['logical_tokens'] == cost and charge['request_hash'] == key
                used += cost
                slot = case + '/' + arm + '/' + charge['stage']
                requests[slot] = dict(request_hash=key, origin=str(origin), tokens=cost)
                calls[arm] += 1
                tokens[arm] += cost
    new = {path: value for path, value in origins.items() if Path(path).is_relative_to(out)}
    assert len(new) == summary['new_calls'] <= p['max_new_calls']
    assert sum(x['tokens'] for x in new.values()) == summary['new_tokens'] <= p['max_new_tokens']

    class Recorded:
        def generate(self, folder, request, output=2048):
            slot = '/'.join(folder.parts[-3:])
            actual = out / 'cases' / Path(slot)
            assert output == 2048 and load(actual / 'REQUEST.json') == request
            consumed.append(slot)
            if not (actual / 'RESULT.json').exists():
                raise InvalidComplete()
            return load(actual / 'RESULT.json')

    parent = load(PARENT / 'PREDICTIONS.json')
    unchanged = []
    with tempfile.TemporaryDirectory(prefix='who_context_audit_', dir=ROOT / 'runs') as temp, ExitStack() as guard:
        for name in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('No network during audit')))
        for row in rows:
            folder = out / 'cases' / row['case']
            for arm in ARMS:
                expected = predictions[row['case']][arm]
                if not row['invalid_frozen_seed']:
                    try:
                        value = solve_context(Path(temp) / row['case'] / arm, row, load(folder / 'PUBLIC.json'),
                                              load(folder / 'SEED.json'), Recorded(), arm == 'context')
                    except InvalidComplete:
                        assert expected['status'] == 'completed_invalid' and expected['decision'] is None
                    else:
                        assert canonical(value) == canonical(normalized(expected)), (row['case'], arm)
                if arm == 'parent':
                    assert canonical(normalized(expected)) == canonical(normalized(parent[row['case']]['full']))
                elif row['case'] not in manifest['changed_cases']:
                    assert canonical(normalized(expected)) == canonical(normalized(parent[row['case']]['full']))
                    unchanged.append(row['case'])
    assert len(consumed) == len(set(consumed)) == len(requests) and set(consumed) == set(requests)
    seed_tokens = sum(x['logical_tokens'] for x in load(out / 'SEED_MANIFEST.json').values())
    report = dict(passed=True, n=184, arms=list(ARMS), exact_executable_case_arm_replays=366,
                  invalid_seed_retained_perarm=1, unchanged_candidate_cases=unchanged,
                  exact_request_replays=len(consumed), controls_match_frozen_parent=True,
                  new_calls=summary['new_calls'], new_tokens=summary['new_tokens'], unknown=0, actual_cost_cny=None,
                  logical_calls={arm: calls[arm]+184 for arm in ARMS},
                  logical_tokens={arm: tokens[arm]+seed_tokens for arm in ARMS}, seed_tokens_perarm=seed_tokens,
                  requests=requests, new_request_proofs=new,
                  protocol_sha256=sha(out / 'PROTOCOL.json'), predictions_sha256=sha(out / 'PREDICTIONS.json'),
                  limitations=p['decision'])
    save(out / 'OFFLINE_AUDIT.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('requests', 'new_request_proofs')}))


def score(out):
    proof = load(out / 'OFFLINE_AUDIT.json')
    assert proof['passed'] and proof['predictions_sha256'] == sha(out / 'PREDICTIONS.json')
    protocol = load(out / 'PROTOCOL.json')
    scorer = Path(protocol['scorer']['path'])
    assert sha(scorer) == protocol['scorer']['sha256']
    spec = importlib.util.spec_from_file_location('official_who_scorer', scorer)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    predictions, rows = load(out / 'PREDICTIONS.json'), load(out / 'COHORT.json')
    parsed = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for group in ('Algorithm-Generated', 'Hand-Crafted'):
            selected = [row for row in rows if row['group'] == group]
            lines = []
            for row in selected:
                d = predictions[row['case']][arm]['decision']
                if d:
                    lines.append(f"Prediction for {row['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            path = out / f'OFFICIAL_EXPORT_{arm}_{group}.txt'
            path.write_text('\n'.join(lines), encoding='utf-8')
            with redirect_stdout(io.StringIO()):
                read = mod.read_predictions(str(path))
            for row in selected:
                parsed[arm][row['case']] = read.get(row['filename'], {})
    results = []
    for row in rows:
        assert sha(Path(row['source'])) == row['source_sha256']
        truth = load(row['source'])
        item = dict(case=row['case'], group=row['group'])
        for arm in ARMS:
            d = parsed[arm][row['case']]
            agent = d.get('predicted_agent') == str(truth['mistake_agent'])
            step = d.get('predicted_step') == str(truth['mistake_step'])
            item[arm] = dict(agent=agent, step=step, joint=agent and step, parsed=bool(d))
        results.append(item)
    totals = {arm: {key: sum(x[arm][key] for x in results) for key in ('agent', 'step', 'joint', 'parsed')} for arm in ARMS}
    assert totals['parent']['joint'] == 72
    wins = [x['case'] for x in results if x['context']['joint'] and not x['parent']['joint']]
    losses = [x['case'] for x in results if x['parent']['joint'] and not x['context']['joint']]
    report = dict(n=184, scores=totals, paired=dict(wins=wins, losses=losses, ties=184-len(wins)-len(losses)),
                  per_case=results, audit_sha256=sha(out / 'OFFLINE_AUDIT.json'), scorer_sha256=sha(scorer),
                  interpretation=protocol['decision'])
    save(out / 'SCORES.json', report)
    save(ROOT / 'reports/WHO_PROPOSER_CONTEXT184_SCORES_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'per_case'}))


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve()
    audit(out)
    score(out)

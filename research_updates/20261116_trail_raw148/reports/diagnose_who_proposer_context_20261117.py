"""All-case, post-seal candidate coverage and paired outcome diagnosis."""
from pathlib import Path
from collections import Counter
from contextlib import redirect_stdout
from math import comb
import hashlib
import importlib.util
import io
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/who_proposer_context184_20261117_01'
ARMS = ('parent', 'context')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def identity(decision):
    return {key: decision[key] for key in ('agent', 'step')} if decision else None


def main():
    audit, score, protocol = (load(OUT / (name + '.json')) for name in ('OFFLINE_AUDIT', 'SCORES', 'PROTOCOL'))
    assert audit['passed'] and audit['predictions_sha256'] == sha(OUT / 'PREDICTIONS.json')
    assert score['audit_sha256'] == sha(OUT / 'OFFLINE_AUDIT.json')
    predictions, rows = load(OUT / 'PREDICTIONS.json'), load(OUT / 'COHORT.json')
    correct = {x['case']: x for x in score['per_case']}
    scorer = Path(protocol['scorer']['path'])
    assert sha(scorer) == protocol['scorer']['sha256']
    spec = importlib.util.spec_from_file_location('official_who_scorer', scorer)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    choices = {}
    for row in rows:
        folder = OUT / 'cases' / row['case']
        public, seed = load(folder / 'PUBLIC.json'), load(folder / 'SEED.json')
        value = dict(seed=identity(seed) if not row['invalid_frozen_seed'] else None)
        for arm in ARMS:
            file = folder / arm / 'before/RESULT.json'
            raw = load(file) if file.exists() else {}
            step = raw.get('alternative_step')
            if type(step) is int and 0 <= step < len(public['history']):
                event = public['history'][step]
                value[arm] = dict(step=step, agent=event.get('name') or event.get('role') or 'Unknown Agent')
            else:
                value[arm] = None
        choices[row['case']] = value
    parsed = {name: {} for name in ('seed', *ARMS)}
    for name in parsed:
        for group in ('Algorithm-Generated', 'Hand-Crafted'):
            selected = [row for row in rows if row['group'] == group]
            lines = []
            for row in selected:
                decision = choices[row['case']][name]
                if decision:
                    lines.append(f"Prediction for {row['filename']}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
            path = OUT / f'DIAGNOSTIC_CHOICES_{name}_{group}.txt'
            path.write_text('\n'.join(lines), encoding='utf-8')
            with redirect_stdout(io.StringIO()):
                values = module.read_predictions(str(path))
            for row in selected:
                parsed[name][row['case']] = values.get(row['filename'], {})
    records, missing_correct, status_counts = [], {name: Counter() for name in ARMS}, {name: Counter() for name in ARMS}
    for row in rows:
        case, folder = row['case'], OUT / 'cases' / row['case']
        assert sha(row['source']) == row['source_sha256']
        truth = load(row['source'])
        matches = {name: value.get('predicted_agent') == str(truth['mistake_agent'])
                         and value.get('predicted_step') == str(truth['mistake_step'])
                   for name, values in parsed.items() for value in [values[case]]}
        record = dict(case=case, seed_joint=matches['seed'], choices=choices[case], variants={})
        for arm in ARMS:
            pred = predictions[case][arm]
            status_counts[arm][pred['status']] += 1
            if matches[arm] and not matches['seed'] and not correct[case][arm]['joint']:
                missing_correct[arm][pred['status']] += 1
            before = load(folder / arm / 'before/RESULT.json') if (folder / arm / 'before/RESULT.json').exists() else {}
            record['variants'][arm] = dict(alternative_joint=matches[arm], oracle=matches['seed'] or matches[arm],
                                           final_joint=correct[case][arm]['joint'], final_decision=identity(pred.get('decision')),
                                           status=pred['status'], proposal_kind=before.get('kind'),
                                           reader_status=pred.get('detail', {}).get('reader_status'))
        record['proposal_changed'] = choices[case]['parent'] != choices[case]['context']
        record['prediction_changed'] = record['variants']['parent']['final_decision'] != record['variants']['context']['final_decision']
        record['paired'] = ('win' if correct[case]['context']['joint'] and not correct[case]['parent']['joint'] else
                            'loss' if correct[case]['parent']['joint'] and not correct[case]['context']['joint'] else 'tie')
        records.append(record)
    total = {arm: dict(seed_plus_alternative_oracle=sum(x['variants'][arm]['oracle'] for x in records),
                       correct_alternative_with_wrong_seed=sum(x['variants'][arm]['alternative_joint'] and not x['seed_joint'] for x in records),
                       correct_alternative_lost_by_final=dict(missing_correct[arm]), statuses=dict(status_counts[arm])) for arm in ARMS}
    malformed = []
    for path in OUT.rglob('api.json'):
        for receipt in load(path)['receipts']:
            if receipt.get('output_valid') is False:
                raw = load(path.parent / receipt['wire_response_file'])
                malformed.append(dict(stage=str(path.parent.relative_to(OUT)), finish_reason=raw['choices'][0].get('finish_reason'),
                                      output_tokens=raw['usage'].get('completion_tokens'), response_sha256=receipt['response_sha256']))
    wins, losses = score['paired']['wins'], score['paired']['losses']
    n, k = len(wins)+len(losses), min(len(wins), len(losses))
    p = min(1.0, 2*sum(comb(n, i) for i in range(k+1))/2**n) if n else 1.0
    net = score['scores']['context']['joint'] - score['scores']['parent']['joint']
    result = dict(n=184, scores=score['scores'], paired=score['paired'], coverage=total,
                  proposal_changed=sum(x['proposal_changed'] for x in records), prediction_changed=sum(x['prediction_changed'] for x in records),
                  gained_correct_alternative=[x['case'] for x in records if x['variants']['context']['alternative_joint'] and not x['variants']['parent']['alternative_joint']],
                  lost_correct_alternative=[x['case'] for x in records if x['variants']['parent']['alternative_joint'] and not x['variants']['context']['alternative_joint']],
                  seed_joint=sum(x['seed_joint'] for x in records), exact_discordant_two_sided_p=p,
                  logical_calls=audit['logical_calls'], logical_tokens=audit['logical_tokens'],
                  logical_token_delta=audit['logical_tokens']['context'] - audit['logical_tokens']['parent'],
                  new_calls=audit['new_calls'], new_tokens=audit['new_tokens'], unknown=0, actual_cost_cny=None,
                  malformed_new_responses=malformed, per_case=records,
                  audit_sha256=sha(OUT / 'OFFLINE_AUDIT.json'), predictions_sha256=sha(OUT / 'PREDICTIONS.json'),
                  decision='retain_as_development_candidate_for_further_validation' if net > 0 else 'reject_no_positive_full_cohort_gain',
                  limitations='All184 exposed development cases. Oracle uses labels only after sealed scoring, is not an algorithm score and cannot select runtime answers. '
                              'Conditional shared-response control, not independent replication. Same caps but increased actual input compute; no stable SOTA/generalization claim.')
    save(ROOT / 'reports/WHO_PROPOSER_CONTEXT184_DIAGNOSIS_20261117.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'per_case'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

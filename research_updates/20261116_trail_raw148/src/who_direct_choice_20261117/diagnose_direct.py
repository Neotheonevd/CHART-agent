"""Post-seal diagnosis of the final semantic-gate removal ablation."""
from study_direct import *
from collections import Counter
from math import comb


def identity(value):
    decision = value.get('decision')
    return None if decision is None else {key: decision[key] for key in ('agent', 'step')}


def main(out):
    a = load(out / 'OFFLINE_AUDIT.json')
    score = load(out / 'SCORES.json')
    predictions = load(out / 'PREDICTIONS.json')
    manifest = load(out / 'CACHE_MANIFEST.json')
    assert a['passed'] and a['predictions_sha256'] == sha(out / 'PREDICTIONS.json')
    assert score['audit_sha256'] == sha(out / 'OFFLINE_AUDIT.json')
    for name, pin in load(out / 'FROZEN.json').items():
        assert sha(out / name) == pin
    correct = {row['case']: row for row in score['per_case']}
    eligible_slots = set(manifest['eligible_case_arm_slots'])
    result_pairs = {}
    for stem in ('route', 'coverage'):
        control, candidate = stem + '_parent', stem + '_direct'
        choices, host_statuses, positions, prior_gates = (Counter() for _ in range(4))
        changes, all_eligible = [], []
        for case, arms in predictions.items():
            old, new = arms[control], arms[candidate]
            changed = identity(old) != identity(new)
            is_eligible = case + '/' + candidate in eligible_slots
            assert not changed or is_eligible
            if not is_eligible:
                continue
            folder = out / 'cases' / case / candidate / 'after'
            packet = json.loads(load(folder / 'REQUEST.json')['messages'][1]['content'])
            raw = load(folder / 'RESULT.json') if (folder / 'RESULT.json').exists() else {}
            assert isinstance(raw, dict)
            receipt = packet.get('reader_receipt') or {}
            pair = packet['candidate_steps']
            position = 'earlier' if pair['alternative'] < pair['incumbent'] else 'later'
            choices[str(raw.get('selected'))] += 1
            host_statuses[new['status']] += 1
            positions[position] += 1
            gain = int(correct[case][candidate]['joint']) - int(correct[case][control]['joint'])
            category = 'win' if gain > 0 else 'loss' if gain < 0 else 'tie'
            prior_gates[old['status'] + '/' + category] += 1
            row = dict(case=case, before=identity(old), after=identity(new), changed=changed,
                       before_status=old['status'], after_status=new['status'],
                       before_joint=correct[case][control]['joint'], after_joint=correct[case][candidate]['joint'],
                       alternative_position=position, relation=receipt.get('relation'),
                       reader_direction=receipt.get('direction'), handoff=receipt.get('handoff', {}).get('status'),
                       selected=raw.get('selected'))
            all_eligible.append(row)
            if changed:
                changes.append(row)
        paired = score['paired'][stem]
        n = len(paired['wins']) + len(paired['losses'])
        k = min(len(paired['wins']), len(paired['losses']))
        exact_p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
        result_pairs[stem] = dict(eligible_count=len(all_eligible), choices=dict(choices), host_statuses=dict(host_statuses),
                                  alternative_positions=dict(positions), prior_gate_outcomes=dict(prior_gates),
                                  changed_predictions=changes, all_eligible_cases=all_eligible,
                                  exact_discordant_two_sided_p=exact_p,
                                  logical_call_delta=a['logical_calls'][candidate] - a['logical_calls'][control],
                                  logical_token_delta=a['logical_tokens'][candidate] - a['logical_tokens'][control], **paired)
    malformed = []
    for path in out.rglob('api.json'):
        for receipt in load(path)['receipts']:
            if receipt.get('output_valid') is not False:
                continue
            wire = load(path.parent / receipt['wire_response_file'])
            malformed.append(dict(stage=str(path.parent.relative_to(out)), finish_reason=wire['choices'][0].get('finish_reason'),
                                  completion_tokens=wire['usage'].get('completion_tokens'), response_sha256=receipt['response_sha256']))
    report = dict(n=184, scores=score['scores'], pairs=result_pairs, malformed_new_responses=malformed,
                  new_calls=a['new_calls'], new_tokens=a['new_tokens'], unknown=0, actual_cost_cny=None,
                  audit_sha256=sha(out / 'OFFLINE_AUDIT.json'), predictions_sha256=sha(out / 'PREDICTIONS.json'),
                  bounds='Both fixed parent-relative comparisons on exposed development tasks. '
                         'Source-bound final semantic-gate removal is an ablation, not a new causal graph. '
                         'Shared-response controls and correlated parent paths are not independent replications.')
    save(ROOT / 'reports/WHO_DIRECT_CHOICE184_DIAGNOSIS_20261117.json', report)
    compact = {stem: {key: value for key, value in row.items() if key not in ('all_eligible_cases', 'changed_predictions')}
               for stem, row in result_pairs.items()}
    print(json.dumps(dict(scores=score['scores'], pairs=compact, malformed_new_responses=malformed)))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

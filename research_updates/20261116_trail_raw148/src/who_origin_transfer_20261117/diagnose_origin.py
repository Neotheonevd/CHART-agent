"""Post-seal paired diagnosis; never used by the inference path."""
from study_origin import *
from collections import Counter
from math import comb


def identity(value):
    decision = value.get('decision')
    return None if decision is None else {key: decision[key] for key in ('agent', 'step')}


def main(out):
    audit = load(out / 'OFFLINE_AUDIT.json')
    score = load(out / 'SCORES.json')
    predictions = load(out / 'PREDICTIONS.json')
    manifest = load(out / 'CACHE_MANIFEST.json')
    assert audit['passed'] and audit['predictions_sha256'] == sha(out / 'PREDICTIONS.json')
    assert score['audit_sha256'] == sha(out / 'OFFLINE_AUDIT.json')
    for name, pin in load(out / 'FROZEN.json').items():
        assert sha(out / name) == pin
    correctness = {row['case']: row for row in score['per_case']}
    eligible_slots = set(manifest['eligible_case_arm_slots'])
    pairs = {}
    for stem in ('route', 'coverage'):
        parent, candidate = stem + '_parent', stem + '_origin'
        rows, changes = [], []
        raw_status, modes, host_status, applied_findings = (Counter() for _ in range(4))
        for case, arms in predictions.items():
            old, new = arms[parent], arms[candidate]
            changed = identity(old) != identity(new)
            is_eligible = case + '/' + candidate in eligible_slots
            assert not changed or is_eligible
            if not is_eligible:
                continue
            folder = out / 'cases' / case / candidate / 'after'
            packet = json.loads(load(folder / 'REQUEST.json')['messages'][1]['content'])
            assert eligible(packet)
            receipt = packet['reader_receipt']
            result = load(folder / 'RESULT.json') if (folder / 'RESULT.json').exists() else None
            raw = result if isinstance(result, dict) else {}
            finding = new.get('state_flow', {}).get('paths', {}).get('finding')
            raw_status[str(raw.get('incumbent_status'))] += 1
            modes[str(raw.get('incumbent_mode'))] += 1
            host_status[new['status']] += 1
            applied_findings[str(finding)] += 1
            row = dict(case=case, before=identity(old), after=identity(new), changed=changed,
                       before_status=old['status'], after_status=new['status'],
                       before_joint=correctness[case][parent]['joint'],
                       after_joint=correctness[case][candidate]['joint'],
                       pair=packet['candidate_steps'], relation=receipt['relation'],
                       reader_direction=receipt['direction'],
                       producer_step=receipt['producer_step'], consumer_step=receipt['consumer_step'],
                       original_handoff=receipt.get('handoff', {}).get('status'),
                       judger_status=raw.get('incumbent_status'), incumbent_mode=raw.get('incumbent_mode'),
                       applied_finding=finding)
            rows.append(row)
            if changed:
                changes.append(row)
        paired = score['paired'][stem]
        n = len(paired['wins']) + len(paired['losses'])
        k = min(len(paired['wins']), len(paired['losses']))
        exact_p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
        pairs[stem] = dict(eligible_count=len(rows), raw_status=dict(raw_status), modes=dict(modes),
                           host_status=dict(host_status), applied_findings=dict(applied_findings),
                           changed_predictions=changes, all_eligible_cases=rows,
                           exact_discordant_two_sided_p=exact_p, **paired)
    malformed = []
    for path in out.rglob('api.json'):
        for receipt in load(path)['receipts']:
            if receipt.get('output_valid') is not False:
                continue
            wire = load(path.parent / receipt['wire_response_file'])
            malformed.append(dict(stage=str(path.parent.relative_to(out)),
                                  finish_reason=wire['choices'][0].get('finish_reason'),
                                  completion_tokens=wire['usage'].get('completion_tokens'),
                                  response_sha256=receipt['response_sha256']))
    result = dict(n=184, scores=score['scores'], pairs=pairs, malformed_new_responses=malformed,
                  new_calls=audit['new_calls'], new_tokens=audit['new_tokens'], unknown=0,
                  actual_cost_cny=None, audit_sha256=sha(out / 'OFFLINE_AUDIT.json'),
                  predictions_sha256=sha(out / 'PREDICTIONS.json'),
                  bounds='Post-seal diagnosis on exposed development tasks; exact cached controls '
                         'are not independent samples. No gold labels enter inference or eligibility. '
                         'Two parent paths are correlated comparisons, not two replications.')
    save(ROOT / 'reports/WHO_ORIGIN_TRANSFER184_DIAGNOSIS_20261117.json', result)
    compact = {stem: {key: value for key, value in pair.items()
                     if key not in ('all_eligible_cases', 'changed_predictions')}
               for stem, pair in pairs.items()}
    print(json.dumps(dict(scores=score['scores'], pairs=compact, malformed_new_responses=malformed)))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

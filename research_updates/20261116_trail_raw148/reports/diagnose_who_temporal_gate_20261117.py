"""Post-seal diagnosis only. No policy, candidate selection or score rewriting."""
from pathlib import Path
from collections import Counter
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/who_proposer_context184_20261117_01'
DIAG = ROOT / 'reports/WHO_PROPOSER_CONTEXT184_DIAGNOSIS_20261117.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prior = load(DIAG)
    assert prior['audit_sha256'] == sha(RUN / 'OFFLINE_AUDIT.json')
    assert prior['predictions_sha256'] == sha(RUN / 'PREDICTIONS.json')
    records = []
    for row in prior['per_case']:
        seed = row['choices']['seed']
        for arm in ('parent', 'context'):
            alternative = row['choices'][arm]
            temporal = ('earlier' if alternative['step'] < seed['step'] else
                        'later' if alternative['step'] > seed['step'] else 'same') if seed and alternative else 'absent'
            folder = RUN / 'cases' / row['case'] / arm / 'after'
            request, judgment = {}, {}
            if (folder / 'REQUEST.json').exists():
                request = json.loads(load(folder / 'REQUEST.json')['messages'][-1]['content'])
            if (folder / 'RESULT.json').exists():
                judgment = load(folder / 'RESULT.json')
            receipt = request.get('reader_receipt') or {}
            item = row['variants'][arm]
            records.append(dict(case=row['case'], arm=arm, temporal=temporal,
                                seed_step=seed['step'] if seed else None,
                                alternative_step=alternative['step'] if alternative else None,
                                status=item['status'], seed_joint=row['seed_joint'],
                                alternative_joint=item['alternative_joint'], final_joint=item['final_joint'],
                                reader_direction=receipt.get('direction'), relation=receipt.get('relation'),
                                handoff=(receipt.get('handoff') or {}).get('status'),
                                judged_alternative_status=judgment.get('alternative_status'),
                                judged_incumbent_status=judgment.get('incumbent_status')))
    summary = {}
    for arm in ('parent', 'context'):
        rows = [x for x in records if x['arm'] == arm]
        correct_lost = [x for x in rows if x['alternative_joint'] and not x['seed_joint'] and not x['final_joint']]
        blocked_material_earlier = [x for x in rows if x['temporal'] == 'earlier'
                                   and x['reader_direction'] == 'alternative'
                                   and x['judged_alternative_status'] == 'material'
                                   and x['judged_incumbent_status'] == 'still_material']
        summary[arm] = dict(n=len(rows), temporal_counts=dict(Counter(x['temporal'] for x in rows)),
                            correct_alternatives_lost=len(correct_lost),
                            correct_lost_by_temporal=dict(Counter(x['temporal'] for x in correct_lost)),
                            correct_lost_status_temporal=dict(Counter(x['temporal'] + ':' + x['status'] for x in correct_lost)),
                            both_material_earlier_verified_reader=len(blocked_material_earlier),
                            both_material_earlier_correct_alternatives=sum(x['alternative_joint'] for x in blocked_material_earlier),
                            both_material_earlier_correct_seeds=sum(x['seed_joint'] for x in blocked_material_earlier))
    result = dict(n=184, source_diagnosis_sha256=sha(DIAG), audit_sha256=prior['audit_sha256'],
                  definitions_source='https://arxiv.org/html/2505.00212v1#S2',
                  observation='Current host only switches after incumbent premise_refuted or responsibility_displaced. Earliest decisive-error ordering is not separately implemented.',
                  hypothesis='A verified earlier decisive mistake can coexist with a material later mistake; test symmetric recovery assessment and earliest supported decisive choice instead of requiring factual refutation of the later mistake.',
                  decision='Reject a simple earlier-material override: among six original-parent cases with both judged material and an alternative-directed Reader, no alternative is correct and three seeds are correct. Material involvement is not decisive recoverability. A symmetric recovery judgment is a separate untested hypothesis, not an established remedy.',
                  summary=summary, per_case=records, new_model_calls=0,
                  limitations='Label-based, post-sealed diagnostic counts only. Do not treat every material earlier input as decisive or use these rows to select inference outcomes. No new method accuracy is computed. New judges require fixed all-case inputs and fresh sealed evaluation.')
    output = ROOT / 'reports/WHO_TEMPORAL_GATE_DIAGNOSIS_20261117.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}, ensure_ascii=False))


if __name__ == '__main__':
    main()

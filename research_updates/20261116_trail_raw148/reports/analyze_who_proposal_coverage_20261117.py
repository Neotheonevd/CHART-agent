"""Inspect public-input coverage before proposing another Who candidate.

No attribution labels or model calls. Measure source text available to the
original proposer, not whether missing text is causally useful.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/who_state_flow_full184_20261117_02'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def covered(text, excerpts):
    spans = []
    for excerpt in excerpts:
        if not excerpt:
            continue
        cursor = 0
        while True:
            position = text.find(excerpt, cursor)
            if position < 0:
                break
            spans.append((position, position + len(excerpt)))
            cursor = position + 1
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end-start for start, end in merged), merged


def main():
    audit = load(BASE / 'OFFLINE_AUDIT.json')
    assert audit['passed']
    records = []
    for row in load(BASE / 'COHORT.json'):
        folder = BASE / 'cases' / row['case']
        public = load(folder / 'PUBLIC.json')
        request_path = folder / 'full/before/REQUEST.json'
        if not request_path.exists():
            assert row['invalid_frozen_seed']
            records.append(dict(case=row['case'], frozen_invalid_seed=True))
            continue
        payload = json.loads(load(request_path)['messages'][1]['content'])
        spans = {step: [] for step in range(len(public['history']))}
        for event in payload['original_events']:
            spans[event['step']].extend(quote['text'] for quote in event['excerpts'])
        for event in payload['terminal_observations'].values():
            spans[event['step']].append(event['text'])
        steps = []
        for i, event in enumerate(public['history']):
            text = event['content']
            assert all(excerpt in text for excerpt in spans[i])
            count, intervals = covered(text, spans[i])
            steps.append(dict(step=i, chars=len(text), covered_chars=count,
                              omitted_chars=len(text)-count, intervals=intervals))
        total = sum(item['chars'] for item in steps)
        count = sum(item['covered_chars'] for item in steps)
        records.append(dict(case=row['case'], frozen_invalid_seed=False, total_chars=total, covered_chars=count,
                            coverage=count/total if total else 1, omitted_steps=sum(x['omitted_chars'] > 0 for x in steps),
                            completely_unseen_steps=sum(x['chars'] > 0 and x['covered_chars'] == 0 for x in steps),
                            request_sha256=sha(request_path), public_sha256=sha(folder / 'PUBLIC.json'), steps=steps))
    valid = [row for row in records if not row['frozen_invalid_seed']]
    report = dict(n=184, proposer_cases=len(valid), invalid_seed_retained=184-len(valid), model_calls=0,
                  cases_with_omitted_text=sum(x['omitted_steps'] > 0 for x in valid),
                  cases_with_completely_unseen_steps=sum(x['completely_unseen_steps'] > 0 for x in valid),
                  raw_chars=sum(x['total_chars'] for x in valid), covered_chars=sum(x['covered_chars'] for x in valid),
                  median_case_coverage=sorted(x['coverage'] for x in valid)[len(valid)//2],
                  min_case_coverage=min(x['coverage'] for x in valid),
                  original_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'), cases=records,
                  limitation='Public text coverage only, no attribution labels used. Omitted text need not be relevant; '
                             'adding it has not been evaluated and can increase noise/cost.')
    path = ROOT / 'reports/WHO_PROPOSER_INPUT_COVERAGE_20261117.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}))


if __name__ == '__main__':
    main()

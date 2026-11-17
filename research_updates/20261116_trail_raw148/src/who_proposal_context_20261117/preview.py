"""Freeze proposal input expansion over all184 without any model calls."""
from pathlib import Path
import sys
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'who_state_flow_v2_20261117'))
from adapter import ROOT, load, save, sha, build, HTTPConfig
from context import augment, RESERVATION_CAP, WINDOW
import argparse
import json

BASE = ROOT / 'runs/who_state_flow_full184_20261117_02'


def prepare(out):
    assert out.is_relative_to(ROOT / 'runs')
    audit = load(BASE / 'OFFLINE_AUDIT.json')
    assert audit['passed']
    for name, pin in load(BASE / 'FROZEN.json').items():
        assert sha(BASE / name) == pin
    for path, pin in load(BASE / 'PROTOCOL.json')['code'].items():
        assert sha(ROOT / path) == pin
    out.mkdir(parents=True, exist_ok=False)
    rt = build()
    provider = rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048))
    reservation = lambda request: provider.prepare(request)[1]
    rows, records = load(BASE / 'COHORT.json'), []
    assert len(rows) == 184
    for row in rows:
        folder = BASE / 'cases' / row['case']
        if row['invalid_frozen_seed']:
            records.append(dict(case=row['case'], frozen_invalid_seed=True, changed=False))
            continue
        original = load(folder / 'full/before/REQUEST.json')
        public = load(folder / 'PUBLIC.json')
        assert sha(folder / 'PUBLIC.json') == row['public_sha256']
        request, stats = augment(original, public['history'], reservation)
        target = out / 'requests' / row['case'] / 'REQUEST.json'
        save(target, request)
        assert (request != original) == stats['changed']
        records.append(dict(case=row['case'], frozen_invalid_seed=False,
                            parent_request_sha256=sha(folder / 'full/before/REQUEST.json'),
                            request_sha256=sha(target), **stats))
    valid = [x for x in records if not x['frozen_invalid_seed']]
    report = dict(n=184, new_calls=0, phase='Input preparation only; no live evaluation protocol yet.',
                  changed_cases=sum(x['changed'] for x in valid), invalid_seed_retained=1,
                  added_characters=sum(x['added_chars'] for x in valid),
                  originally_unseen_steps=sum(len(x['originally_unseen_steps']) for x in valid),
                  newly_visible_steps=sum(len(x.get('newly_visible_steps', [])) for x in valid),
                  max_proposal_reservation=max(x['reservation'] for x in valid), reservation_cap=RESERVATION_CAP,
                  window_chars=WINDOW, parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'),
                  code={str(path.relative_to(ROOT)): sha(path) for path in OWN.glob('*.py')},
                  candidate='Only add exact omitted original windows at proposal generation, preserve all original fields/prompt. '
                            'First cover unseen registered steps, then distribute further windows across steps. '
                            'Reader, final source-binding and semantic gates remain original; no labels, per-case exception or stage retry.',
                  next='Integrate this exact request transformation into original StateFlowCase and freeze both parent/candidate '
                       'all184 execution, three post-seed slots and total200k known-plus-reserved budget. '
                       'Fully replay controls, retain invalid seed/outputs, stop on unknown. No score or efficacy claim yet.',
                  cases=records)
    save(out / 'PREVIEW.json', report)
    save(ROOT / 'reports/WHO_PROPOSER_CONTEXT184_PREFLIGHT_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key not in ('cases', 'code')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out.resolve())

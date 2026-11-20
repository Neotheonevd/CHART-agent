"""Execute all original controls and verify every changed first request offline."""
from execution import *
import tempfile
import socket
from unittest.mock import patch
from contextlib import ExitStack
sys.path.insert(0, str(THIS.parent / 'who_coverage_route_20261117'))
from study_coverage import parent_cache
from v28_rsi.core import canonical

BASE = ROOT / 'runs/who_state_flow_full184_20261117_02'
PREVIEW = ROOT / 'runs/who_proposer_context_preview184_20261117_01'


class ChangedRequest(Exception):
    pass


class InvalidComplete(Exception):
    pass


def main():
    preview = load(PREVIEW / 'PREVIEW.json')
    for file, pin in preview['code'].items():
        assert sha(ROOT / file) == pin
    bank, manifest, slots = parent_cache()
    rt = build()
    provider = rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048))
    parents, rows = load(BASE / 'PREDICTIONS.json'), load(BASE / 'COHORT.json')
    checks, changed, same = [], [], []

    class Recorded:
        def __init__(self, name, enabled):
            self.name, self.enabled = name, enabled

        def generate(self, folder, request, output=2048):
            assert output == 2048
            key = digest(provider.prepare(request)[0])
            slot = self.name + '/' + folder.name
            if self.enabled and folder.name == 'before':
                frozen = load(PREVIEW / 'requests' / self.name / 'REQUEST.json')
                assert request == frozen
                if key != slots[slot]:
                    changed.append(self.name)
                    raise ChangedRequest()
            assert key == slots[slot]
            checks.append(dict(case=self.name, enabled=self.enabled, stage=folder.name, request_hash=key))
            raw = bank[key][0]
            if raw is None:
                raise InvalidComplete()
            return copy.deepcopy(raw)

    with tempfile.TemporaryDirectory(prefix='who_context_preflight_', dir=ROOT / 'runs') as temp, ExitStack() as guard:
        for target in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, target, side_effect=AssertionError('Offline preflight')))
        for row in rows:
            if row['invalid_frozen_seed']:
                continue
            folder = BASE / 'cases' / row['case']
            for enabled in (False, True):
                try:
                    result = solve_context(Path(temp) / row['case'] / str(enabled), row,
                        load(folder / 'PUBLIC.json'), load(folder / 'SEED.json'), Recorded(row['case'], enabled), enabled)
                except ChangedRequest:
                    assert enabled
                except InvalidComplete:
                    assert parents[row['case']]['full']['status'] == 'completed_invalid'
                else:
                    expected = {k: v for k, v in parents[row['case']]['full'].items() if k not in ('charges', 'valid')}
                    assert canonical(result) == canonical(expected)
                    if enabled:
                        same.append(row['case'])
    assert len(changed) == len(set(changed)) == preview['changed_cases'] == 182
    assert len(same) == 1
    report = dict(passed=True, n=184, original_executable_controls=183, frozen_invalid_seed_retained=1,
                  unchanged_candidate_paths=same, changed_candidate_requests=changed,
                  exact_original_request_slots=len(checks), new_model_calls=0,
                  preview_sha256=sha(PREVIEW / 'PREVIEW.json'),
                  code={str(file.relative_to(ROOT)): sha(file) for file in (THIS / 'execution.py', Path(__file__))},
                  next='Source integration passes offline; still freeze paid execution protocol and original-parser audit before live all184 evaluation.')
    save(ROOT / 'reports/WHO_PROPOSER_CONTEXT184_EXECUTION_PREFLIGHT_20261117.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('changed_candidate_requests', 'code')}))


if __name__ == '__main__':
    main()

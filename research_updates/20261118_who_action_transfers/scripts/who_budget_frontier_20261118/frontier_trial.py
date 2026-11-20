"""Seal and audit a scheduler that can reassign budget after each actual return."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile

import frontier as f

prev, a, s = f.previous, f.a, f.s
save, load, sha = s.save, s.load, s.sha
OUT = s.ROOT / 'runs/who_budget_frontier184_20261118_01'


def code():
    paths = [Path(__file__).resolve(), Path(f.__file__), Path(f.experience.__file__)]
    return {p.relative_to(s.ROOT).as_posix(): sha(p) for p in paths}


def prepare():
    rows = prev.verify()
    assert len(rows) == 184
    protocol = dict(arms=list(f.ARMS), n=len(rows), code=code(), caps=prev.base_caps(),
        predecessor_protocol=sha(prev.OUT/'PROTOCOL.json'), reference=sha(a.parent.OUT/'PREDICTIONS.json'),
        primary='frontier versus original 80 under both original phase caps, with 90% and 110% as prespecified sensitivities.',
        dispatch='Secure all seed diagnoses. Compare the next unsent proposal, Reader or final judge across all eligible cases after each response. Use only the visible trace, initial diagnosis, concrete request and earlier budgeted replies. Rank by estimated supported decision changes per remaining token, then original cohort order. Enforce minimum calls and wire reservations before admission. Keep the registered initial outcome if a case cannot finish and count every partial call.',
        learning='The outcome proxy is a changed source-bound final coordinate, independent of correctness. Update only on completed paths. Calibrating on the first 48 counts against their phase allowance. Test removing experience, freezing it after 48, removing source grounding, prioritizing a started case, and using cost only.',
        audit='Freeze all arms and ordered dispatches before applying benchmark labels. Rerun every arm from independently indexed raw response bytes with filesystem and network restrictions. Reconstruct the original 80 per-case decisions and exact fee sequences. Include all cases and report 48/136 separately.',
        exposure='This is the same repeatedly studied public development cohort; results and changes for the legacy 80 and 81 arms were known. This scheduling family was specified before reading joint counts from the separately sealed cohort allocator. No case IDs or label lookups enter routing.',
        accounting='Meter historical deepseek-flash usage. No paid call. Each split separately caps calls and tokens. Fractional limits round down for both resources.')
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT/'PROTOCOL.json', protocol)
    save(OUT/'PROTOCOL_FROZEN.json', dict(sha256=sha(OUT/'PROTOCOL.json')))


def verify():
    rows = prev.verify()
    protocol = load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json') == load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert protocol['code'] == code() and protocol['caps'] == prev.base_caps()
    assert protocol['predecessor_protocol'] == sha(prev.OUT/'PROTOCOL.json')
    assert protocol['reference'] == sha(a.parent.OUT/'PREDICTIONS.json')
    return rows, sha(OUT/'PROTOCOL.json'), protocol['caps']


def verify_reference(rows, publics, backend, root, caps, binding):
    wire = a.parent.parent.wire_audit
    expected = load(a.parent.OUT/'PREDICTIONS.json')
    with wire.file_boundary():
        actual, _ = a.execute('original80', rows, publics, lambda _: backend, root, caps, work_identity=binding)
    for row, original in zip(rows, expected, strict=True):
        assert row['case'] == original['case']
        value = actual[row['case']]
        ref = original['arms']['retained80']
        assert all(value[k] == ref[k] for k in ('decision', 'citation', 'status'))
        assert all(value['charges'][0][k] == v for k, v in ref['seed_charge'].items())
        assert value['charges'][1:] == ref['charges']
    return len(expected)


def run(audit):
    rows, binding, caps = verify()
    publics = {r['case']: s.public_case(r) for r in rows}
    wire = a.parent.parent.wire_audit
    if audit:
        assert all(sha(OUT/n) == v for n, v in load(OUT/'PREDICTIONS_FROZEN.json').items())
        expected = load(OUT/'PREDICTIONS.json')
        traces = load(OUT/'DISPATCH.json')
    records = [dict(case=r['case'], phase=r['phase'], group=r['group'], receipts={}, arms={}) for r in rows]
    schedule, resources = {}, {}
    with s.offline():
        source = a.parent.parent.ProposalSources()
        backend = wire.PhysicalBytes(source) if audit else source
        for arm in f.ARMS:
            with tempfile.TemporaryDirectory(dir=f.HERE) as scratch:
                with (wire.file_boundary() if audit else nullcontext()):
                    actual, schedule[arm] = f.execute(arm, rows, publics, lambda _: backend, Path(scratch), caps, binding)
            for record in records:
                case = record['case']
                value = actual[case]
                assert not (value['pending'] and value['decision'] != value['initial'])
                record['arms'][arm] = prev.capture(value, record['receipts'])
            if audit:
                assert traces[arm] == schedule[arm]
                assert all(r['arms'][arm] == o['arms'][arm] for r, o in zip(records, expected, strict=True))
            pieces = list(schedule[arm].values())
            fraction = {'frontier90': 90, 'frontier110': 110}.get(arm, 100)
            for phase, piece in schedule[arm].items():
                for k in ('calls', 'tokens'):
                    ceiling = caps[phase][k]*fraction//100
                    assert piece['caps'][k] == ceiling and piece['final'][k] <= ceiling
                assert piece['seeds']['calls'] == sum(r['phase'] == phase for r in rows)
                assert piece['final']['calls'] == piece['base']['calls'] + len(piece['trace'])
                assert piece['final']['tokens'] == piece['base']['tokens'] + sum(r['tokens'] for r in piece['trace'])
            resources[arm] = {k: sum(p['final'][k] for p in pieces) for k in ('calls', 'tokens')}
            resources[arm].update(completed=sum(p['completed'] for p in pieces), partially_funded=sum(p['partially_funded'] for p in pieces))
            print(('Audited' if audit else 'Ran'), arm, flush=True)
        if audit:
            with tempfile.TemporaryDirectory(dir=f.HERE) as scratch:
                matched = verify_reference(rows, publics, backend, Path(scratch), caps, binding)
    if audit:
        assert records == expected and schedule == traces
        save(OUT/'AUDIT.json', dict(passed=True, n=len(rows), exact_parent_ledgers=matched,
            independently_reconstructed_arm_cases=len(rows)*len(f.ARMS), resources=resources,
            predictions_sha256=sha(OUT/'PREDICTIONS.json'), protocol_sha256=binding,
            dispatch_sha256=sha(OUT/'DISPATCH.json'), new_remote_calls=0, new_cost_cny=0, historical_billed_cny=None))
    else:
        save(OUT/'PREDICTIONS.json', records)
        save(OUT/'DISPATCH.json', schedule)
        save(OUT/'PREDICTIONS_FROZEN.json', {k: sha(OUT/k) for k in ('PROTOCOL.json', 'DISPATCH.json', 'PREDICTIONS.json')})


def grade():
    rows, _, _ = verify()
    audit = load(OUT/'AUDIT.json')
    assert audit['passed'] and audit['predictions_sha256'] == sha(OUT/'PREDICTIONS.json')
    records = load(OUT/'PREDICTIONS.json')
    for record, reference, old in zip(records, load(a.parent.OUT/'PREDICTIONS.json'), load(s.predecessor.OUT/'PREDICTIONS.json'), strict=True):
        assert record['case'] == reference['case'] == old['case']
        for arm, name in [('original80', 'retained80'), ('original81', 'reopen_expanded')]:
            record['arms'][arm] = dict(decision=reference['arms'][name]['decision'])
        record['arms']['frozen76'] = dict(decision=old['arms']['frozen76']['decision'])
        record['base'] = record['arms']['original80']['decision']
    sys.path.insert(0, str(a.e.HERE.parent/'who_observed_requirements_20261118'))
    import score as official
    arms = (*f.ARMS, 'original80', 'original81', 'frozen76')
    data, _, _, scorer, groups = official.benchmark(OUT, rows, records, arms, 'frontier', 'frozen76')
    for name, group in groups.items():
        values = [r for r in data.values() if name in ('all', r['phase'], r['group'])]
        for baseline in ('original80', 'original81'):
            group['vs'+baseline[-2:]] = {arm: official.pairs(values, arm, baseline) for arm in f.ARMS}
    save(OUT/'SCORES.json', dict(passed=True, summary=groups, per_case=list(data.values()),
        official_scorer_sha256=scorer, predictions_sha256=audit['predictions_sha256'], audit_sha256=sha(OUT/'AUDIT.json')))
    save(OUT/'DONE.json', dict(passed=True, score_sha256=sha(OUT/'SCORES.json'), audit_sha256=sha(OUT/'AUDIT.json')))
    print({k: v['joint'] for k, v in groups['all']['arms'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'predict', 'audit', 'score'))
    phase = parser.parse_args().phase
    if phase in ('predict', 'audit'):
        run(phase == 'audit')
    else:
        {'prepare': prepare, 'score': grade}[phase]()

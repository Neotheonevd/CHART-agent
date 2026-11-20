"""Register the source of a terminal rejection in the budgeted Who&When runner."""
import argparse
from contextlib import ExitStack, closing
from functools import lru_cache
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import urllib.request
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().with_name('who_rejected_claims_20261118')))
import rejected_trial as study


def execute(rows, publics, exchange_by_case, folder, caps, binding):
    """Run the base once, then validate proposed source changes against its real seed and trace."""
    a = study.a
    base, schedule = a.execute('online', rows, publics, exchange_by_case, folder, caps, work_identity=binding)
    results = {}
    with ExitStack() as stack:
        books = {}
        for phase in schedule:
            uri = (folder / (phase + '.sqlite')).resolve().as_uri() + '?mode=ro'
            books[phase] = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        for row in rows:
            case = row['case']
            public = publics[case]
            a.e.native.reject_gold(public)
            original = base[case]
            result = dict(decision=original['decision'], charges=original['charges'], status='retained', citation=None)
            results[case] = result
            graph = study.policy.build(public)
            choice = study.policy.decide(graph, a.b.registry(public), original['decision'], 'terminal_rejection')
            target = choice['decision']
            if target == original['decision']:
                continue
            seed = study.entry.admitted_seed(books[row['phase']], row, public, original['charges'][0])
            if not seed:
                result['status'] = 'no_executable_seed'
                continue
            refs = [v['value'] for index in choice['used'] for v in graph[index]['assertions']
                    if v['action']['step'] == target['step']]
            if not refs:
                result['status'] = 'missing_source_value'
                continue
            ref = min(refs, key=lambda v: (v['start'], v['end']))
            history = public['history']
            if ref != study.policy.evidence.locator(history, ref['step'], ref['start'], ref['end']):
                raise ValueError('Source locator no longer matches the supplied trace')
            bound, trace, _, _ = a.e.native.bootstrap(case, public, seed)
            action = dict(start=ref['start'], end=ref['end'], kind='rejected_source_value')
            winner, status, receipt = a.b.nom.commit(bound, trace, target, action,
                'The original speaker asserted this value before a later speaker explicitly rejected it.')
            result['status'] = status
            if status == 'committed':
                if winner != target or receipt['sha256'] != ref['sha256']:
                    raise ValueError('State-flow registrar returned a conflicting source')
                result.update(decision=winner, citation=receipt)
    return results, schedule


def verify_transport():
    a, s = study.a, study.s
    rows = study.verify()
    freeze = s.load(study.OUT / 'PREDICTIONS_FROZEN.json')
    assert all(s.sha(study.OUT / name) == h for name, h in freeze.items())
    expected = {r['case']: r for r in s.load(study.OUT / 'PREDICTIONS.json')}
    publics = {r['case']: s.public_case(r) for r in rows}
    caps = study.parent.prev.base_caps()
    binding = s.sha(study.parent.PARENT / 'PROTOCOL.json')
    wire = a.parent.parent.wire_audit
    with s.offline(), tempfile.TemporaryDirectory(dir=a.HERE) as tmp:
        folder = Path(tmp)
        codec = a.e.http_library()
        http = wire.HTTPFixture(wire.PhysicalBytes(a.parent.parent.ProposalSources()))

        @lru_cache(maxsize=None)
        def exchange(case):
            return a.e.durable.AuditedExchange(folder / 'journals' / case, codec, wire.TEST_ENV)

        with wire.file_boundary(), patch.dict(os.environ, {wire.TEST_ENV: 'offline-fixture-value'}), patch.object(urllib.request, 'urlopen', http):
            records, schedule = execute(rows, publics, exchange, folder, caps, binding)
            assert len(records) == len(expected) == len(rows)
            for case, result in records.items():
                frozen = expected[case]
                assert result['decision'] == frozen['arms']['terminal_rejection']['decision']
                assert result['charges'] == frozen['charges']
                assert exchange(case).submitted == len(result['charges'])
            exchange.cache_clear()

        def forbid(*args):
            raise AssertionError('Completed ledger requested a new exchange')

        with wire.file_boundary(), patch.object(urllib.request, 'urlopen', side_effect=forbid):
            restored, again = execute(rows, publics, lambda _: forbid, folder, caps, binding)
            assert restored == records and again == schedule
    calls = sum(len(r['charges']) for r in records.values())
    assert len(http.sent) == calls
    registered = {case: r['citation'] for case, r in records.items() if r['status'] == 'committed'}
    assert all(r['status'] in ('committed', 'retained') for r in records.values())
    proof = dict(passed=True, cases=len(rows), registered_sources=registered, original_decisions_retained=len(rows)-len(registered),
                 exact_per_case_ledgers=len(rows), codec_submissions=calls, completed_restart_submissions=0,
                 tokens=sum(f['tokens'] for r in records.values() for f in r['charges']), new_remote_calls=0, new_cost_cny=0,
                 parent_protocol_sha256=binding, protocol_sha256=s.sha(study.OUT / 'PROTOCOL.json'),
                 predictions_sha256=freeze['PREDICTIONS.json'], script_sha256=s.sha(Path(__file__)))
    s.save(study.OUT / 'DEPLOYMENT_VERIFIED.json', proof)
    print(proof, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify', required=True, action='store_true', help='Run the read-only physical-byte transport comparison')
    cli.parse_args()
    verify_transport()

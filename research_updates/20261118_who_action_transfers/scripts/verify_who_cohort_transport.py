"""Interrupt the cohort run after seven seed receipts, resume through the real codec, then replay it without transport."""
from functools import lru_cache
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().with_name('who_cohort_allocation_20261118')))
import cohort_trial as study


def main():
    a,s=study.a,study.s
    rows=study.verify()
    caps=study.base_caps()
    binding=s.sha(study.OUT/'PROTOCOL.json')
    frozen=s.load(study.OUT/'PREDICTIONS_FROZEN.json')
    assert all(s.sha(study.OUT/n)==v for n,v in frozen.items())
    outcomes=s.load(study.OUT/'PREDICTIONS.json')
    expected=s.load(study.OUT/'ALLOCATION.json')['online']
    publics={r['case']:s.public_case(r) for r in rows}
    wire=a.parent.parent.wire_audit
    group=study.PHASES[0]
    first=[r for r in rows if r['phase']==group]
    with s.offline(), tempfile.TemporaryDirectory(dir=a.HERE) as temp:
        root=Path(temp)
        bank=wire.PhysicalBytes(a.parent.parent.ProposalSources())
        http=wire.HTTPFixture(bank)
        lib=a.e.http_library()

        @lru_cache(maxsize=None)
        def adapter(case):
            return a.e.durable.AuditedExchange(root/'journals'/case,lib,wire.TEST_ENV)

        with wire.file_boundary(), patch.dict(os.environ,{wire.TEST_ENV:'offline-fixture-value'}), patch.object(urllib.request,'urlopen',http):
            ledger=a.budget.CohortLedger(root/(group+'.sqlite'),caps[group]['calls'],caps[group]['tokens'],
                dict(identity=binding,arm='online',phase=group,order=a.e.core.digest([r['case'] for r in first])))
            try:
                timeline=a.budget.Timeline(ledger)
                for r in first[:7]:
                    case=r['case']
                    a.initial(r,publics[case],timeline,adapter(case))
                prefix=timeline.totals()
                assert prefix==ledger.totals() and prefix['calls']==len(http.sent)==7
            finally:
                ledger.close()
            adapter.cache_clear()
            staged,report=a.execute('online',rows,publics,adapter,root,caps,work_identity=binding)
            assert report==expected
            for record in outcomes:
                case=record['case']
                registry={}
                assert study.capture(staged[case],registry)==record['arms']['online']
                assert all(record['receipts'][k]==v for k,v in registry.items())
            total=sum(p['final']['calls'] for p in report.values())
            assert len(http.sent)==total
            for r in rows:
                case=r['case']
                assert adapter(case).submitted==len(staged[case]['charges'])-int(case in [x['case'] for x in first[:7]])
            adapter.cache_clear()

        def forbid(*args):
            raise AssertionError('Completed ledger asked for a new exchange')

        with wire.file_boundary(), patch.object(urllib.request,'urlopen',side_effect=forbid):
            restored,ordered=a.execute('online',rows,publics,lambda _:forbid,root,caps,work_identity=binding)
            assert restored==staged and ordered==report
    proof=dict(passed=True,cases=len(rows),arm='online',interrupted_after=prefix,codec_submissions=total,
             resumed_new_submissions=total-7,completed_restart_submissions=0,
             restored_tokens=sum(p['final']['tokens'] for p in report.values()),
             remote_sockets=0,new_cost_cny=0,protocol_sha256=binding,predictions_sha256=frozen['PREDICTIONS.json'],
             script_sha256=s.sha(Path(__file__)))
    s.save(study.OUT/'TRANSPORT_VERIFIED.json',proof)
    print(proof,flush=True)


if __name__=='__main__':
    main()

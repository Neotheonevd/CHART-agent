"""Run the paired source-review candidate through a per-case provider with durable cohort-wide reservations."""

import argparse
from contextlib import closing
from functools import lru_cache, partial
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import urllib.request
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_adjudication_factors_20261118")))
import two_sided as study


def execute(mode, cohort, publics, exchange_by_case, folder, phase_caps, *, work_identity):
    """Each exchange returns verified response bytes for a single case and its admitted request ordinal."""
    if mode not in study.MODES:
        raise ValueError("Unknown source-review condition")
    a,rules=study.a,study.rules
    scheduler=study.cohort.scheduler()
    learned=a.policy.Experience()
    results,schedules={},{}
    implementation=rules.engine.core.digest({"adapter":study.sha(Path(__file__)),"study":study.code(),"scheduler":study.cohort.code()})
    folder.mkdir(parents=True,exist_ok=True)
    for phase in study.cohort.PHASES:
        rows=[r for r in cohort if r["phase"]==phase]
        # Each raw public input binds its case identity and order on restart.
        cohort_digest=rules.engine.core.digest([[r["case"],r["group"],r["filename"],rules.engine.core.digest(publics[r["case"]])] for r in rows])
        binding=dict(study=work_identity,implementation=implementation,mode=mode,phase=phase,cohort=cohort_digest)
        memory=a.budget.CohortLedger(folder/(phase+".sqlite"),phase_caps[phase]["calls"],phase_caps[phase]["tokens"],binding)
        events={}
        contract=mode if phase=="evaluation" and mode!="reference83" else rules.DEFAULT
        scheduler.EfficientCase=partial(study.SymmetricCase,contract=contract,expanded=False,shortcut=False,events=events)
        try:
            timeline=a.budget.Timeline(memory)
            outputs,report=scheduler.execute_phase("online",rows,publics,exchange_by_case,folder/phase,timeline,learned)
            if timeline.totals()!=memory.totals():
                raise ValueError("Chronological and physical ledgers differ")
        finally:
            memory.close()
        schedules[phase]={k:report[k] for k in ("caps","seeds","base","final","unstarted","opening_order","start_state","end_state")}
        with closing(sqlite3.connect((folder/(phase+".sqlite")).resolve().as_uri()+"?mode=ro",uri=True)) as db:
            for r in rows:
                c=r["case"]
                value=outputs[c]
                decision=study.cohort.grouped_trial.terminal(r,publics[c],value,db)
                results[c]=dict(decision=decision,charges=value["charges"],before_terminal=value["decision"])
    return results,schedules


def verify(modes):
    a,s=study.a,study.s
    rows,caps=study.verify()
    files=s.load(study.OUT/"PREDICTIONS_FROZEN.json")
    assert all(s.sha(study.OUT/k)==h for k,h in files.items())
    predicted={r["case"]:r for r in s.load(study.OUT/"PREDICTIONS.json")}
    schedules=s.load(study.OUT/"SCHEDULES.json")
    publics={r["case"]:s.public_case(r) for r in rows}
    wire=study.fixed.wire
    codec=a.e.http_library()
    bank=wire.PhysicalBytes(a.parent.parent.ProposalSources())
    stats={}
    with s.offline(),tempfile.TemporaryDirectory(dir=study.rules.HERE) as tmp:
        for mode in modes:
            folder=Path(tmp)/mode
            @lru_cache(maxsize=None)
            def exchange(case):
                return a.e.durable.AuditedExchange(folder/"journal"/case,codec,wire.TEST_ENV)
            http=wire.HTTPFixture(bank)
            bind=a.e.core.digest(dict(sources=study.code(),entry=s.sha(Path(__file__)),protocol=s.sha(study.OUT/"PROTOCOL.json")))
            with wire.file_boundary(),patch.dict(os.environ,{wire.TEST_ENV:"offline-fixture-value"}),patch.object(urllib.request,"urlopen",http):
                first,timeline=execute(mode,rows,publics,exchange,folder/"ledgers",caps,work_identity=bind)
            assert timeline==schedules[mode]
            for c,value in first.items():
                cell=predicted[c]["arms"][mode]
                fees=[predicted[c]["receipts"][key] for key in cell["fees"]]
                assert value==dict(decision=cell["decision"],charges=fees,before_terminal=cell["before_terminal"])
                assert len(fees)==exchange(c).submitted
            exchange.cache_clear()
            def no_send(*args):
                raise AssertionError("A completed paid-equivalent slot attempted dispatch after restart")
            with wire.file_boundary(),patch.object(urllib.request,"urlopen",side_effect=no_send):
                second,again=execute(mode,rows,publics,lambda _:no_send,folder/"ledgers",caps,work_identity=bind)
            assert first==second and timeline==again
            calls=sum(len(v["charges"]) for v in first.values())
            assert calls==len(http.sent)
            stats[mode]=dict(reproduced_cases=len(first),codec_calls=calls,
                             tokens=sum(f["tokens"] for v in first.values() for f in v["charges"]),
                             completed_restart_submissions=0)
    proof=dict(passed=True,modes=stats,entry_sha256=s.sha(Path(__file__)),protocol_sha256=files["PROTOCOL.json"],
               predictions_sha256=files["PREDICTIONS.json"],new_remote_calls=0,new_cost_cny=0)
    out=study.OUT/"DEPLOYMENT_VERIFIED.json"
    if out.exists() and s.load(out)!=proof:
        raise ValueError("A different verification is already recorded for this run")
    s.save(out,proof)
    print(stats,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",required=True,action="store_true",help="Use archived provider bytes and a disabled network")
    cli.parse_args()
    verify(("reference83","paired_terminal","pair_only","all_pairs"))

"""Verify every kind of substitution through the actual HTTP codec and durable scheduler."""
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import tempfile
import urllib.request
from unittest.mock import patch

import slot_trial as study


def verify():
    trial,method,s,a=study.trial,study.method,study.s,study.a
    rows,caps=study.verify()
    frozen=s.load(study.OUT/"PREDICTIONS_FROZEN.json")
    assert all(s.sha(study.OUT/k)==h for k,h in frozen.items())
    expected=s.load(study.OUT/"PREDICTIONS.json")["original"]
    schedules=s.load(study.OUT/"SCHEDULES.json")["original"]
    wire=trial.wire
    pubs={r["case"]:s.public_case(r) for r in rows}
    bind=s.sha(study.OUT/"PROTOCOL.json")
    cases={}
    with s.offline(),tempfile.TemporaryDirectory(dir=trial.HERE) as tmp:
        bank=wire.PhysicalBytes(a.parent.parent.ProposalSources())
        codec=a.e.http_library()
        for name in ("paid_final","paid_reader","closed_final","seed_only_proposal"):
            folder=Path(tmp)/name
            http=wire.HTTPFixture(bank)
            @lru_cache(maxsize=None)
            def exchange(case):
                return a.e.durable.AuditedExchange(folder/"journal"/case,codec,wire.TEST_ENV)
            def execute(back):
                return method.execute(name,rows,pubs,back,folder/"state",caps,bind)
            with wire.file_boundary(),patch.dict(os.environ,{wire.TEST_ENV:"offline-fixture-value"}),patch.object(urllib.request,"urlopen",http):
                values,plan=execute(exchange)
            assert plan==schedules[name]
            keys=[]
            for r in expected:
                c=r["case"];cell=r["arms"][name];v=values[c]
                assert v["event"]==cell["event"] and v["decision"]==cell["decision"]
                fees=[r["receipts"][k] for k in cell["fees"]]
                assert v["charges"]==fees and exchange(c).submitted==len(fees)
                keys.extend(cell["fees"])
            assert Counter(keys)==Counter(http.sent)
            exchange.cache_clear()
            def no_send(*_):
                raise AssertionError("Restart tried to submit a completed slot")
            with wire.file_boundary(),patch.object(urllib.request,"urlopen",side_effect=no_send):
                again,again_plan=execute(lambda _:no_send)
            assert again==values and again_plan==plan
            cases[name]=dict(reproduced_cases=len(values),codec_calls=len(keys),
                tokens=sum(f["tokens"] for v in values.values() for f in v["charges"]),
                substitutions=sum(bool(v["event"] and v["event"]["status"]=="replaced") for v in values.values()),
                completed_restart_submissions=0)
            print(name,cases[name],flush=True)
    proof=dict(passed=True,modes=cases,entry_sha256=s.sha(Path(method.__file__)),script_sha256=s.sha(Path(__file__)),
               protocol_sha256=bind,predictions_sha256=frozen["PREDICTIONS.json"],new_remote_calls=0,new_cost_cny=0)
    dest=study.OUT/"DEPLOYMENT_VERIFIED.json"
    if dest.exists() and s.load(dest)!=proof:
        raise ValueError("A different provider verification is already saved")
    s.save(dest,proof)


if __name__=="__main__":
    verify()

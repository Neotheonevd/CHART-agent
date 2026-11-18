"""Independently deploy one registered condition, then compare exact answers and charged requests."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import tempfile
from unittest.mock import patch

import binding_trial as b


def main(arm):
    rows=b.verify()
    audit=b.load(b.OUT/"AUDIT.json")
    scores=b.load(b.OUT/"SCORES.json")
    done=b.load(b.OUT/"DONE.json")
    assert done["passed"] and done["score_sha256"]==b.sha(b.OUT/"SCORES.json") and audit["passed"]
    assert audit["predictions_sha256"]==b.sha(b.OUT/"PREDICTIONS.json") and scores["audit_sha256"]==b.sha(b.OUT/"AUDIT.json")
    expected=b.load(b.OUT/"PREDICTIONS.json")
    counts=scores["summary"]["all"]["arms"][arm]
    ledger=[]
    with ExitStack() as guards,tempfile.TemporaryDirectory(dir=b.OUT) as scratch:
        for name in ("connect","connect_ex"):
            guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError("Independent offline deployment")))
        archive=b.B.Archive()
        evidence=b.Evidence(archive)
        for row,ref in zip(rows,expected,strict=True):
            case=row["case"]
            assert case==ref["case"]
            public,seed,fee=archive.seed(row)
            b.entry.p.shown_to_seed(row,public,archive.seeds[case])
            transport=b.entry.p.Gate(archive,case,False)
            result,added=b.run_case(row,public,seed,fee,Path(scratch)/case,transport,evidence,arm)
            assert result==ref["arms"][arm] and fee==ref["seed_charge"] and transport.charges==ref["charges"]
            assert added==([] if arm in b.policy.LOCAL_ARMS else ref["additional"])
            d=result["decision"]
            assert d is None or b.policy.bound(d,b.registry(public))
            ledger.append(dict(case=case,decision=d,post_calls=len(transport.charges)+len(added),
                               tokens=fee["tokens"]+sum(c["tokens"] for c in transport.charges+added)))
    report=dict(passed=True,arm=arm,n=len(ledger),joint=counts["joint"],actor=counts["actor"],step=counts["step"],
         bound_decisions=sum(v["decision"] is not None for v in ledger),exact_source_decisions_and_ledgers=len(ledger),
         logical_calls=len(ledger)+sum(v["post_calls"] for v in ledger),logical_tokens=sum(v["tokens"] for v in ledger),
         new_provider_calls=0,new_cost_cny=0,per_case=ledger,score_sha256=done["score_sha256"],
         verification_script_sha256=b.sha(Path(__file__)))
    path=b.OUT/("DEPLOYED_"+arm+".json")
    if path.exists():
        assert report==b.load(path)
    else:
        b.save(path,report)
    print(json.dumps({k:v for k,v in report.items() if k!="per_case"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=tuple(v for v in b.policy.ARMS if v not in ("parent","frozen76")))
    main(cli.parse_args().arm)

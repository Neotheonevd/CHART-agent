"""Replay every new 81/184 request through the persisted provider codec and reopen its journal."""
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_reopened_review_20261118")))
import followup as f

s,u=f.s,f.u


def main():
    rows=f.verify()
    audit=s.load(f.OUT/"AUDIT.json")
    assert audit["passed"] and audit["predictions_sha256"]==s.sha(f.OUT/"PREDICTIONS.json")
    records=s.load(f.OUT/"PREDICTIONS.json")
    tool=f.parent.wire_audit
    with s.offline(),tempfile.TemporaryDirectory(dir=u.HERE) as tmp:
        path=Path(tmp)
        bank=tool.PhysicalBytes(f.parent.ProposalSources())
        http=tool.HTTPFixture(bank)
        lib=f.e.http_library()
        publics=[s.public_case(r) for r in rows]
        resumed=0
        f.p.prepare.cache_clear()
        with tool.file_boundary():
            for row,public,rec in zip(rows,publics,records,strict=True):
                held=rec["arms"]["reopen_expanded"]
                original=[v["request"] for v in [held["seed_charge"],*held["charges"]]]
                before=len(http.sent)
                pc=path/row["case"]
                durable=f.e.durable.AuditedExchange(pc/"journal",lib,tool.TEST_ENV)
                with patch.dict(os.environ,{tool.TEST_ENV:"offline-fixture-value"}),patch.object(urllib.request,"urlopen",http):
                    assert f.deploy(row,public,pc/"first",durable,"reopen_expanded")==held
                assert durable.submitted==len(original) and http.sent[before:]==original
                again=f.e.durable.AuditedExchange(pc/"journal",lib,tool.TEST_ENV)
                with patch.object(urllib.request,"urlopen",side_effect=AssertionError("Cannot send a second request")):
                    assert f.deploy(row,public,pc/"again",again,"reopen_expanded")==held
                assert again.submitted==0 and again.reused==len(original)
                resumed+=again.reused
    assert resumed==len(http.sent)==audit["resources"]["reopen_expanded"]["calls"]
    data=dict(passed=True,cases=len(rows),http_bodies=len(http.sent),unique=len(set(http.sent)),resumed_from_journal=resumed,
              physical_new_calls=0,remote_sockets=0,predictions_sha256=audit["predictions_sha256"],script_sha256=s.sha(Path(__file__)))
    s.save(f.OUT/"TRANSPORT_VERIFIED.json",data)
    print(data)


if __name__=="__main__":
    main()

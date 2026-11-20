"""Independently reopen every case and verify the same provider code with a socket-free HTTP fixture."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import io as bytesio
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
from unittest.mock import patch

from archive_exchange import MissingRequest, Sources
import wire_probes
import wire_study as s

TEST_ENV="WHO_WIRE_OFFLINE_FIXTURE_KEY"


class PhysicalBytes:
    def __init__(self, sources):
        self.table={}
        for key, variants in sources.index.items():
            if len(variants)!=1:
                continue
            origin,receipt=next(iter(variants.values()))
            old=s.load(origin/"REQUEST.json")
            for stage in (("indexed",) if receipt["response_mode"]=="plain_text" else ("seed","before")):
                req=s.io.Request.build(stage,old)
                if req.key==key:
                    self.table[key]=sources.body(req)
                    break
            else:
                raise ValueError("Could not reconstruct historical wire body")

    def body(self,req):
        if req.key not in self.table or req.key!=s.e.core.digest(req.body):
            raise MissingRequest(req)
        return self.table[req.key]

    def __call__(self,ordinal,req):
        return self.body(req)


@contextmanager
def file_boundary():
    """Deny historical runs, reports, labels, and credentials to the inference process."""
    active=[True]
    def guard(event,args):
        if active[0] and event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            name=os.fsdecode(args[0]).replace("\\","/").lower()
            if any(x in name for x in ("/reports/","/runs/","/datasets/")) or name.split("/")[-1].startswith(".env"):
                raise PermissionError("The model-facing evaluation cannot read an archive or credential file")
    sys.addaudithook(guard)
    try:
        yield
    finally:
        active[0]=False


class HTTPFixture:
    def __init__(self,bank):
        self.bank=bank
        self.sent=[]

    def __call__(self,request,timeout):
        assert request.full_url=="https://api.deepseek.com/chat/completions" and request.get_method()=="POST" and timeout==45
        obj=json.loads(request.data)
        assert request.data==s.e.core.canonical(obj).encode("utf8") and obj["thinking"]=={"type":"disabled"} and obj["stream"] is False
        key=hashlib.sha256(request.data).hexdigest()
        stream=bytesio.BytesIO(self.bank.table[key])
        stream.status=200
        self.sent.append(key)
        return stream


def rehearsal(rows,publics,bank,records,old,scratch,cal):
    http=HTTPFixture(bank)
    library=s.e.http_library()
    resumed=0
    independent=0
    with file_boundary():
        for row,public,rec,prior in zip(rows,publics,records,old,strict=True):
            p=scratch/row["case"]
            reference=rec["arms"]["retained80"]
            start=len(http.sent)
            fresh=s.e.durable.AuditedExchange(p/"journal",library,TEST_ENV)
            with patch.dict(os.environ,{TEST_ENV:"offline-fixture-value"}), patch.object(urllib.request,"urlopen",http):
                result=s.one(row,public,p/"control",fresh)
            physical=[c["request"] for c in [reference["seed_charge"],*reference["charges"]]]
            assert result==reference and http.sent[start:]==physical and fresh.submitted==len(physical)
            s.expect_parent(result,prior)
            again=s.e.durable.AuditedExchange(p/"journal",library,TEST_ENV)
            with patch.object(urllib.request,"urlopen",side_effect=AssertionError("Repeated dispatch")):
                assert s.one(row,public,p/"resume",again)==result and again.reused==len(physical) and again.submitted==0
            resumed+=again.reused
            for name in s.ARMS:
                opts=s.settings(name,row["phase"],cal["state"])
                new=s.one(row,public,p/("isolated_"+name),bank,**opts)
                assert new==rec["arms"][name] and len(new["charges"])<=3
                assert sum(c["tokens"] for c in new["charges"])<=s.io.POST_TOKENS
                cite=new["citation"]
                if cite:
                    snippet=public["history"][cite["step"]]["content"][cite["start"]:cite["end"]]
                    assert hashlib.sha256(snippet.encode()).hexdigest()==cite["sha256"]
                independent+=1
    return dict(cases=len(rows),constructed_http_requests=len(http.sent),unique_bodies=len(set(http.sent)),
                durable_resumed_without_dispatch=resumed,separately_reopened_arms=independent,
                runtime_historical_files_denied=True,sockets_used=0)


def expect_error(kind,call):
    try:
        call()
    except kind:
        return
    raise AssertionError("Expected the transaction to stop")


def edge_cases(scratch):
    lib=s.e.http_library()
    template={"messages":[dict(role="user",content="Report the observed event as JSON.")]}
    seed=s.io.Request.build("seed",template)
    review=s.io.Request.build("before",template)
    changed=s.io.Request.build("seed",{"messages":[dict(role="user",content="Return a different JSON field.")]})
    def client(name):
        return s.e.durable.AuditedExchange(scratch/name,lib,TEST_ENV)
    def reply(raw):
        stream=bytesio.BytesIO(raw)
        stream.status=200
        return stream
    with patch.dict(os.environ,{TEST_ENV:"offline-fixture-value"}):
        def failure(request,timeout):
            raise TimeoutError("offline injected timeout")
        with patch.object(urllib.request,"urlopen",side_effect=failure) as endpoint:
            for _ in range(2):
                expect_error(s.io.UnresolvedExchange,lambda:client("unknown")(0,seed))
            assert endpoint.call_count==1
        with patch.object(urllib.request,"urlopen",side_effect=lambda *a,**kw:reply(wire_probes.fixture("{truncated"))) as endpoint:
            saved=client("malformed")
            session=s.io.Session(saved)
            billed=session.ask(seed)
            assert billed.parsed is None and billed.charge["tokens"]==11
            assert s.io.Session(client("malformed")).ask(seed).raw_sha256==billed.raw_sha256
            expect_error(s.io.UnresolvedExchange,lambda:client("malformed")(0,changed))
            saved.bind({"controller":"first"})
            expect_error(s.io.UnresolvedExchange,lambda:saved.bind({"controller":"changed"}))
            locked=client("contended")
            with s.e.durable.locked(locked.folder/"slot_00"):
                expect_error(s.e.durable.ActiveSlot,lambda:locked(0,seed))
            assert endpoint.call_count==1
            journal=next((saved.folder/"slot_00").glob("attempt_*/api.json"))
            wire_path=journal.parent/s.load(journal)["receipts"][0]["wire_response_file"]
            wire_path.write_bytes(b"invalidated fixture")
            expect_error(s.io.UnresolvedExchange,lambda:saved(0,seed))
        with patch.object(urllib.request,"urlopen",side_effect=lambda *a,**kw:reply(wire_probes.fixture({},tokens=seed.reserve+1))) as endpoint:
            for _ in range(2):
                expect_error(s.io.UnresolvedExchange,lambda:client("overrun")(0,seed))
            assert endpoint.call_count==1
        with patch.object(urllib.request,"urlopen",side_effect=lambda *a,**kw:reply(wire_probes.fixture({}))) as endpoint:
            pre=client("unused")
            empty=pre.folder/"slot_00/attempt_0000"
            empty.mkdir(parents=True)
            s.save(empty/"api.json",dict(calls=0,used_tokens=0,unknown_reserved_tokens=0,receipts=[]))
            assert s.io.Session(pre).ask(seed).parsed=={} and endpoint.call_count==1
        direct=s.io.Session(lambda ordinal,req:wire_probes.fixture({}))
        direct.ask(seed)
        huge=s.io.Request.build("before",{"messages":[dict(role="user",content="x"*s.io.POST_TOKENS)]})
        expect_error(s.io.BudgetStop,lambda:direct.ask(huge))
        for stage in ("before","judge","after"):
            direct.ask(s.io.Request.build(stage,template))
        expect_error(s.io.BudgetStop,lambda:direct.ask(s.io.Request.build("indexed",template)))
        assert len(direct.post)==3
        uncertain=s.io.Session(lambda n,req:b"{}")
        expect_error(s.io.UnresolvedExchange,lambda:uncertain.ask(seed))
        expect_error(s.io.UnresolvedExchange,lambda:uncertain.ask(review))
        assert uncertain.failed["reserve"]==seed.reserve
    return dict(unknown_blocks_retry=True,inflight_owner_excluded=True,completed_invalid_billed=True,
                binding_mismatch_blocked=True,corrupt_response_blocked=True,overrun_blocks_retry=True,
                recoverable_undispatched_slot=True,token_and_call_admission=True,unresolved_reservation=True)


def main():
    rows, records=s.verify(), s.frozen()
    old=s.load(s.predecessor.OUT/"PREDICTIONS.json")
    cal=s.load(s.OUT/"CALIBRATION.json")
    assert s.e.core.digest(cal["state"])==s.load(s.OUT/"STATE_FROZEN.json")["state_sha256"]
    with s.offline(),tempfile.TemporaryDirectory(dir=s.e.HERE) as temp:
        scratch=Path(temp)
        archive=Sources()
        bank=PhysicalBytes(archive)
        publics=[s.public_case(r) for r in rows]
        assert s.calibration(rows,scratch/"training",bank)==cal
        harness=rehearsal(rows,publics,bank,records,old,scratch/"rehearsal",cal)
        harness["transaction_tests"]=edge_cases(scratch/"faults")
        probes=wire_probes.run(rows,scratch/"interventions",bank)
    s.save(s.OUT/"AUDITED_REHEARSAL.json",harness)
    s.save(s.OUT/"INTERVENTIONS.json",probes)
    resources={}
    for a in s.ARMS:
        answers=[r["arms"][a] for r in records]
        fees=[c for v in answers for c in [v["seed_charge"],*v["charges"]]]
        diagnostics=[v["review"] for v in answers if v["review"]]
        resources[a]=dict(calls=len(fees),tokens=sum(c["tokens"] for c in fees),
                reviewer=dict(Counter(v["head"] for v in diagnostics)),held_switches=sum(bool(v.get("held")) for v in diagnostics),
                differing_final_pairs=sum(v["decision"]!=r["base"] for r,v in zip(records,answers,strict=True)))
    grouped={}
    for conditions in cal["charges"].values():
        for fees in conditions.values():
            for c in fees:
                pair=(c["response"],c["tokens"])
                assert grouped.setdefault(c["request"],pair)==pair
    warm={c["request"] for r in records if r["phase"]=="calibration" for c in
          [r["arms"]["retained80"]["seed_charge"],*r["arms"]["retained80"]["charges"]]}
    extra=set(grouped)-warm
    s.save(s.OUT/"AUDIT.json",dict(passed=True,n=len(rows),exact_parent_ledgers=len(rows),
        protocol_sha256=s.sha(s.OUT/"PROTOCOL.json"),predictions_sha256=s.sha(s.OUT/"PREDICTIONS.json"),
        resources=resources,registry_journals=archive.journal_count,unique_physical_bodies=len(bank.table),
        supplemental_calibration=dict(unique_calls=len(grouped),tokens=sum(v[1] for v in grouped.values()),
            additional_to_regular_warmup=len(extra),additional_tokens=sum(grouped[k][1] for k in extra)),
        transport_audit_sha256=s.sha(s.OUT/"AUDITED_REHEARSAL.json"),probe_sha256=s.sha(s.OUT/"INTERVENTIONS.json"),
        physical_new_calls=0,new_cost_cny=0,historical_billed_cny=None))
    print(json.dumps(dict(rehearsal=harness,probes=probes["counts"],resources=resources)))

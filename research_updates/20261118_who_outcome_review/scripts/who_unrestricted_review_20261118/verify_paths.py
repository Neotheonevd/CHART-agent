"""Replay the unrestricted composite and stop each missing path at its exact final request."""
import argparse
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("multistage_source",HERE.parent/"who_multistage_review_20261118/study.py")
M=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=M
spec.loader.exec_module(M)
B,R=M.BASE,M.R
load,save,sha,native=M.load,M.save,M.sha,M.native
OUT=B.PROJECT/"runs/who_unrestricted_review184_20261118_01"


def checked_sources():
    rows,audit=M.verify(M.OUT)
    assert sha(M.OUT/"OFFLINE_AUDIT.json")==load(M.OUT/"DONE.json")["audit_sha256"]
    for name,pin in load(M.OUT/"PREDICTIONS_FROZEN.json").items():
        assert sha(M.OUT/name)==pin
    return rows,audit


def prepare(out):
    rows,_=checked_sources()
    assert out.is_relative_to(B.PROJECT/"runs")
    parent=load(M.OUT/"OFFLINE_AUDIT.json")
    needed=parent["unrestricted_missing"]
    assert len(needed)==len(set(r["request"] for r in needed))
    out.mkdir(parents=True,exist_ok=False)
    (out/"REQUEST_HASHES.txt").write_text("\n".join(r["request"] for r in needed)+"\n",encoding="ascii")
    protocol=dict(n=len(rows),code_sha256=sha(Path(__file__)),parent_protocol=sha(M.OUT/"PROTOCOL.json"),
        parent_predictions=sha(M.OUT/"PREDICTIONS.json"),parent_audit=sha(M.OUT/"OFFLINE_AUDIT.json"),
        rule="Keep source-view learning. Apply terminal-routed review to compact and expanded views. Freeze all candidates and requests before consulting labels.",
        receipt_scan="Search both available local study run roots for matching api.json receipts. Verify actual provider body, raw response, model, charge and status for every hit. A missing final stays explicitly unavailable.",
        bounds="Report solved comparable paths, a worst/best interval on all184, and a tighter upper bound given the two allowed answers per unresolved case. The bound uses the official parser after sealing. Do not export constructed candidate outputs as final predictions, filter cases or use labels in inference.",
        request_hashes_sha256=sha(out/"REQUEST_HASHES.txt"),new_calls=0)
    save(out/"PROTOCOL.json",protocol)
    save(out/"PROTOCOL_FROZEN.json",{"sha256":sha(out/"PROTOCOL.json")})


def verify(out):
    p=load(out/"PROTOCOL.json")
    assert sha(out/"PROTOCOL.json")==load(out/"PROTOCOL_FROZEN.json")["sha256"] and p["code_sha256"]==sha(Path(__file__))
    assert p["parent_audit"]==sha(M.OUT/"OFFLINE_AUDIT.json") and p["parent_predictions"]==sha(M.OUT/"PREDICTIONS.json")
    assert p["request_hashes_sha256"]==sha(out/"REQUEST_HASHES.txt")
    return checked_sources()


def scan(out):
    verify(out)
    roots=[str(B.ARCHIVE/"runs"),str(B.PROJECT/"runs")]
    hashes=set((out/"REQUEST_HASHES.txt").read_text(encoding="ascii").splitlines())
    files=subprocess.run(["rg","--files","--hidden","--no-ignore","-g","api.json",*roots],check=True,encoding="utf-8",capture_output=True).stdout.splitlines()
    search=subprocess.run(["rg","-l","--hidden","--no-ignore","-F","-g","api.json","-f",str(out/"REQUEST_HASHES.txt"),*roots],encoding="utf-8",capture_output=True)
    assert search.returncode in (0,1),search.stderr
    hits={}
    for target in search.stdout.splitlines():
        path=Path(target).resolve()
        for r in load(path).get("receipts",[]):
            if r.get("request_hash") in hashes:
                hits.setdefault(r["request_hash"],[]).append(dict(journal=str(path),sha256=sha(path),status=r.get("status")))
    proof=dict(api_journals=len(files),roots=roots,request_hashes=len(hashes),
        inventory_digest=native.digest(sorted(files)),exact_journal_hits=hits,
        nonreceipt_text_matches=len(search.stdout.splitlines())-len({v["journal"] for vs in hits.values() for v in vs}),
        new_calls=0)
    save(out/"LOCAL_RECEIPT_SCAN.json",proof)
    print(json.dumps(dict(scanned=len(files),requested=len(hashes),hits=len(hits))))


class Missing(Exception):
    pass


class UnrestrictedGate(R.Recorded):
    def __init__(self,cid,audit,provider,hits):
        super().__init__(cid,M.P.EXPANDED,audit,provider)
        self.direct=False
        self.hits=hits
        self.missing=None

    def generate(self,folder,request,output=2048):
        if folder.name!="after" or not self.direct:
            return super().generate(folder,request,output)
        assert output==2048 and [c["stage"] for c in self.calls]==["before","judge"]
        body,reserve=self.provider.prepare(request)
        key=native.digest(body)
        assert self.used+reserve<=200000
        assert body["model"]=="deepseek-flash" and body["temperature"]==0 and body["thinking"]=={"type":"disabled"}
        expected=M.OUT/"missing_unrestricted_requests"/(key+".json")
        assert expected.is_file() and load(expected)==request
        allowed=self.hits.get(key,[])
        if not allowed:
            self.missing=dict(request=key,request_file_sha256=sha(expected),reserved_tokens=reserve,
                              prefix_tokens=self.used,remaining_case_tokens=200000-self.used)
            raise Missing()
        verified=[]
        for ref in allowed:
            path=Path(ref["journal"])
            assert sha(path)==ref["sha256"]
            ledger=load(path)
            receipt,=[r for r in ledger["receipts"] if r.get("request_hash")==key]
            assert receipt["status"]=="COMPLETE" and not receipt.get("budget_overrun") and not ledger["unknown_reserved_tokens"]
            original,other_reserve=self.provider.prepare(load(path.parent/"REQUEST.json"))
            assert original==body and other_reserve==reserve==receipt["reserved_tokens"]
            file=path.parent/receipt["wire_response_file"]
            assert sha(file)==receipt["response_sha256"]
            wire=load(file)
            assert wire["id"]==receipt["response_id"] and wire["model"]=="deepseek-flash"
            assert wire["usage"]==receipt["usage"] and wire["usage"]["total_tokens"]<=reserve
            verified.append((receipt["response_sha256"],wire,receipt))
        assert len({v[0] for v in verified})==1,"Conflicting historical draws require a separately frozen coupling"
        response_hash,wire,receipt=verified[0]
        self.calls.append(dict(stage="after",request=key,response=response_hash,tokens=wire["usage"]["total_tokens"]))
        self.used+=wire["usage"]["total_tokens"]
        try:
            parsed=json.loads(wire["choices"][0]["message"]["content"])
        except json.JSONDecodeError as exc:
            assert receipt.get("output_valid") is False
            raise R.CompletedInvalid() from exc
        assert native.digest(parsed)==receipt["parsed_response_hash"]
        return parsed


class UniversalCase(R.E.ContextCase):
    def review(self,folder,packet,receipt):
        proof=M.rule.route_evidence(self.comparison,receipt,self.sources,self.terminal)
        self.inner.direct=bool(proof["terminal"])
        if not self.inner.direct:
            return super().review(folder,packet,receipt)
        step=self.comparison["alternative"]
        names=sorted({source["speaker"] for source in self.sources.values() if source["step"]==step})
        assert len(names)==1
        self.allowed_answers=[{"agent":self.incumbent["agent"],"step":self.incumbent["step"]},
                              {"agent":names[0],"step":step}]
        raw=self.ask(folder/"after",native.DIRECT_PROMPT,packet)
        self.paths,self.status=native.decide_direct(raw,packet,receipt,self.sources,self.incumbent)


def run(out):
    rows,audit=verify(out)
    parent={r["case"]:r for r in load(M.OUT/"PREDICTIONS.json")}
    compact={r["case"]:r["plan"] for r in load(B.DEFAULT/"PLANS.json")}
    scan_proof=load(out/"LOCAL_RECEIPT_SCAN.json")
    archive=B.Archive()
    (out/"STARTED.json").open("x",encoding="utf-8").close()
    result=[]
    with ExitStack() as guard, tempfile.TemporaryDirectory(dir=out) as temp:
        for key in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,key,side_effect=AssertionError("Offline recovery")))
        for row in rows:
            cid=row["case"]
            earlier=parent[cid]
            view=earlier["choices"]["full"]
            public,seed,charge=archive.seed(row)
            assert earlier["seed"]==charge
            path=Path(temp)/cid
            reference=earlier["paths"][view]
            missing,allowed=None,None
            if view=="compact_outcome":
                current=B.solve(archive,path,row,public,seed,"terminal_routed",compact[cid])
                charges,decision,status=current["charges"],current["decision"],current["status"]
            else:
                assert view=="wide_facts"
                gate=UnrestrictedGate(cid,audit,archive.provider,scan_proof["exact_journal_hits"])
                bound,history,packet,cards=native.bootstrap(cid,public,seed)
                solver=UniversalCase(gate,bound,history,True)
                try:
                    solver.solve(path,native.FixedTrial(),packet,cards)
                    raw_decision=solver.commit()
                    decision={"agent":raw_decision["agent"],"step":raw_decision["step"]}
                    status=solver.status
                except Missing:
                    missing,allowed=gate.missing,solver.allowed_answers
                    decision,status=None,"missing_exact_final_response"
                except R.CompletedInvalid:
                    decision,status=None,"completed_invalid"
                charges=gate.calls
                assert gate.direct==bool(reference.get("unrestricted_direct"))
                if gate.direct:
                    expected=reference["unrestricted_direct"]
                    assert (missing["request"] if missing else charges[-1]["request"])==expected["body_sha256"]
                    prefix=charges if missing else charges[:-1]
                    assert len(prefix)==2 and prefix==reference["charges"][:2]
            if view=="compact_outcome" or not reference.get("unrestricted_direct"):
                assert decision==reference["decision"] and status==reference["status"] and charges==reference["charges"]
            result.append(dict(case=cid,phase=row["phase"],view=view,decision=decision,status=status,charges=charges,
                               seed=charge,missing=missing,allowed_if_missing=allowed))
    save(out/"PATHS.json",result)
    save(out/"PATHS_FROZEN.json",{n:sha(out/n) for n in ("PATHS.json","PROTOCOL.json","LOCAL_RECEIPT_SCAN.json")})
    print(json.dumps(dict(n=len(result),unavailable=sum(bool(r["missing"]) for r in result),new_calls=0)))


def bounds(out):
    rows,_=verify(out)
    for name,pin in load(out/"PATHS_FROZEN.json").items():
        assert sha(out/name)==pin
    result=load(out/"PATHS.json")
    assert [r["case"] for r in rows]==[r["case"] for r in result]
    metadata={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    scorer=Path(load(R.SOURCE/"PROTOCOL.json")["scorer"]["path"])
    assert sha(scorer)==load(R.SOURCE/"PROTOCOL.json")["scorer"]["sha256"]
    sp=importlib.util.spec_from_file_location("who_bound_parser",scorer)
    mod=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    parsed={}
    for group in sorted({r["group"] for r in metadata.values()}):
        rs=[r for r in result if metadata[r["case"]]["group"]==group]
        for idx in (0,1):
            lines=[]
            for r in rs:
                d=r["allowed_if_missing"][idx] if r["missing"] else r["decision"]
                if d:
                    name=metadata[r["case"]]["filename"]
                    lines.append(f"Prediction for {name}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            path=out/f"DIAGNOSTIC_POSSIBILITIES_{idx}_{group}.txt"
            path.write_text("\n".join(lines),encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                ps=mod.read_predictions(str(path))
            for r in rs:
                parsed[r["case"],idx]=ps.get(metadata[r["case"]]["filename"],{})
    scored=[]
    for r in result:
        cid=r["case"]
        meta=metadata[cid]
        assert sha(meta["source"])==meta["source_sha256"]
        truth=load(meta["source"])
        correct=[]
        for i in (0,1):
            p=parsed[cid,i]
            correct.append(p.get("predicted_agent")==str(truth["mistake_agent"]) and p.get("predicted_step")==str(truth["mistake_step"]))
        if not r["missing"]:
            assert correct[0]==correct[1]
        scored.append(dict(case=cid,phase=r["phase"],available=not bool(r["missing"]),
                           measured_joint=None if r["missing"] else correct[0],
                           missing_any_possible=any(correct) if r["missing"] else None))
    def aggregate(rs):
        done=sum(r["available"] for r in rs)
        correct=sum(r["measured_joint"] is True for r in rs)
        hits=sum(r["missing_any_possible"] is True for r in rs)
        return dict(n=len(rs),completed=done,missing=len(rs)-done,measured_joint_on_completed=correct,
            missing_with_either_candidate_correct=hits,unrestricted_worst_best=[correct,correct+len(rs)-done],
            fixed_candidate_joint_bounds=[correct,correct+hits],full_joint=correct if done==len(rs) else None)
    report=dict(passed=True,all=aggregate(scored),by_phase={v:aggregate([r for r in scored if r["phase"]==v])
            for v in ("calibration","evaluation")},new_calls=0,physical_cost_this_run=0,
            per_case=scored,paths_sha256=sha(out/"PATHS.json"),receipt_scan_sha256=sha(out/"LOCAL_RECEIPT_SCAN.json"),
            official_scorer_sha256=sha(scorer),scope="Conditional mathematical upper bound, not a measured full score. No label used in the policy or missing-request schedule.")
    save(out/"BOUNDS.json",report)
    save(out/"DONE.json",dict(passed=True,bounds_sha256=sha(out/"BOUNDS.json"),paths_sha256=report["paths_sha256"]))
    print(json.dumps({k:v for k,v in report.items() if k not in ("per_case","scope")}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","scan","run","bounds"))
    ap.add_argument("--out",type=Path,default=OUT)
    a=ap.parse_args()
    {"prepare":prepare,"scan":scan,"run":run,"bounds":bounds}[a.phase](a.out.resolve())

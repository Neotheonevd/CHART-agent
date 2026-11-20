"""Check the single-policy entry point with an instrumented, offline-only physical-source transport."""
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import socket
import tempfile
from unittest.mock import patch

import entry

B,native=entry.B,entry.native
load,save,sha=B.load,B.save,B.sha
OUT=B.PROJECT/"runs/who_selective_terminal184_20261118_02"
DEPLOY=B.PROJECT/"runs/who_graph_deployment184_20261118_01"


class VerificationTransport(B.RecordedGate):
    def generate(self,folder,request,output=2048):
        if folder.name=="after":
            self.head="direct" if request["messages"][0]["content"]==native.DIRECT_PROMPT else "facts"
        return super().generate(folder,request,output)


def run(out):
    trust=load(DEPLOY/"DONE.json")
    assert trust["passed"] and trust["score_sha256"]==sha(DEPLOY/"SCORES.json") and trust["audit_sha256"]==sha(DEPLOY/"OFFLINE_AUDIT.json")
    out.mkdir(parents=True,exist_ok=False)
    cache=B.Archive()
    rows=load(DEPLOY/"PUBLIC_COHORT.json")
    code={p.relative_to(B.PROJECT).as_posix():sha(p) for p in [Path(__file__),Path(entry.__file__),B.WORKTREE/"draft_rsi/graph_strategy.py",B.WORKTREE/"draft_rsi/outcome_review.py"]}
    save(out/"PROTOCOL.json",dict(source_prediction=sha(DEPLOY/"PREDICTIONS.json"),code=code,n=len(rows),
         policy="Only run the selected policy. Open each genuine seed, evaluate the pre-review cue on its public event, then call the actual native compact solver only if admitted. No supplied per-case plan, no graph, no extra feedback, and no label at inference. Unavailable or UNKNOWN charges raise.",new_calls=0))
    seen=[]
    with ExitStack() as guard,tempfile.TemporaryDirectory(dir=out) as temp:
        for k in ("connect","connect_ex"):
            guard.enter_context(patch.object(socket.socket,k,side_effect=AssertionError("Offline verification")))
        for row in rows:
            cid=row["case"]
            public,seed,cost=cache.seed(row)
            gate=VerificationTransport(cache,cid,False)
            result=entry.run_case(cid,public,seed,Path(temp)/cid,gate)
            if result["route"]!="compact":
                assert not gate.charges
            assert all(sum(x["tokens"] for x in gate.charges[:i])+c["reserve"]<=200000 and 0<c["tokens"]<=c["reserve"] for i,c in enumerate(gate.charges))
            assert len(gate.charges)<=3
            seen.append(dict(case=cid,decision=result["decision"],route=result["route"],status=result["status"],
                             final_head=result["head"],charges=gate.charges,seed_charge=cost))
    save(out/"DECISIONS.json",seen)
    save(out/"DECISIONS_FROZEN.json",dict(sha256=sha(out/"DECISIONS.json"),protocol=sha(out/"PROTOCOL.json")))
    previous=load(DEPLOY/"PREDICTIONS.json")
    by_case={r["case"]:r for r in load(DEPLOY/"SCORES.json")["per_case"]}
    indexed=B.ARCHIVE/"runs/who_indexed_full184_20261116_01"
    path=indexed/"code_snapshot/evaluate.py"
    assert sha(path)==load(indexed/"PROTOCOL.json")["code"]["evaluate.py"]
    spec=importlib.util.spec_from_file_location("single_terminal_official_parser",path)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    decoded={}
    for group in ("Algorithm-Generated","Hand-Crafted"):
        cohort=[(r,s) for r,s in zip(rows,seen,strict=True) if r["group"]==group]
        lines=[]
        for r,record in cohort:
            d=record["decision"]
            if d:
                lines.append(f"Prediction for {r['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
        file=out/f"OFFICIAL_{group}.txt"
        file.write_bytes("\n".join(lines).encode("utf-8"))
        with redirect_stdout(io.StringIO()):
            parsed=parser.read_predictions(str(file))
        decoded.update({r["case"]:parsed.get(r["filename"]) for r,_ in cohort})
    source={r["case"]:r for r in load(B.FACTS/"COHORT.json")}
    counts=Counter()
    for actual,old in zip(seen,previous,strict=True):
        cid=actual["case"]
        assert cid==old["case"] and decoded[cid]==old["arms"]["stop_at_trigger"]["parsed"]
        assert actual["charges"]==old["arms"]["stop_at_trigger"]["charges"] and actual["seed_charge"]==old["seed_charge"]
        assert sha(source[cid]["source"])==source[cid]["source_sha256"]
        truth=load(source[cid]["source"])
        value=decoded[cid] or {}
        who=value.get("predicted_agent")==str(truth["mistake_agent"])
        when=value.get("predicted_step")==str(truth["mistake_step"])
        actual_scores=dict(agent=who,step=when,joint=who and when)
        assert all(by_case[cid]["arms"]["stop_at_trigger"][k]==v for k,v in actual_scores.items())
        counts.update(actual_scores)
    report=dict(passed=True,cases=len(seen),exact_decisions=184,exact_per_case_ledgers=184,
        n_joint=counts["joint"],n_agent=counts["agent"],n_step=counts["step"],official_parser_sha256=sha(path),
        calls_including_seeds=sum(1+len(r["charges"]) for r in seen),
        tokens_including_seeds=sum(r["seed_charge"]["tokens"]+sum(c["tokens"] for c in r["charges"]) for r in seen),
        routes=dict(Counter(r["route"] for r in seen)),post_seed_calls_on_retained=0,physical_new_calls=0,
        source_score_sha256=trust["score_sha256"],decisions_sha256=sha(out/"DECISIONS.json"))
    save(out/"AUDIT.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    run(OUT)

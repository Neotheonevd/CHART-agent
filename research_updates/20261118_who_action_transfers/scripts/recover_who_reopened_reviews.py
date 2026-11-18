"""Search physical journals for exact missing final reviews, then bound reachable coordinates."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().with_name("who_reopened_review_20261118")))
import followup as f
import wire_probes

s,p,e,io=f.s,f.p,f.e,f.u.io


def pending_records():
    f.verify()
    assert all(s.sha(f.OUT/n)==v for n,v in s.load(f.OUT/"PREDICTIONS_FROZEN.json").items())
    return [r for r in s.load(f.OUT/"PREDICTIONS.json") if "pending" in r["arms"][f.u.PARTIAL]]


def targets():
    return {v["case"]:v["arms"][f.u.PARTIAL]["pending"] for v in pending_records()}


def prepare():
    spec=dict(script_sha256=s.sha(Path(__file__)),targets=targets(),predictions_sha256=s.sha(f.OUT/"PREDICTIONS.json"),
        scope="All api.json files under who* run directories in the local project and historical research archive. Match exact request bodies only. "
              "Independently validate eligible receipts. If more than one distinct wire remains, treat the outcome as unresolved.",
        bound="For an unmatched terminal direct review with a valid seed and two completed post-seed slots, the deployed native validator can "
              "return only the incumbent, the proposed source-bound alternative, or a completed-invalid result. Enumerate the deterministic "
              "remaining registration for all three with the final slot occupied. Demonstrate the unmodified controller on synthetic responses "
              "as a functional cross-check. Freeze the reachable coordinates before assigning correctness. No response or score imputation.")
    s.save(f.OUT/"RECOVERY_PROTOCOL.json",spec)
    s.save(f.OUT/"RECOVERY_PROTOCOL_FROZEN.json",dict(sha256=s.sha(f.OUT/"RECOVERY_PROTOCOL.json")))


def collect(backend,look_for):
    areas={"project":s.ROOT/"runs","archive":p.b.B.ARCHIVE/"runs"}
    inventory={}
    matches=Counter()
    for label,root in areas.items():
        for sub in sorted(root.glob("who*")):
            if not sub.is_dir():
                continue
            for entry in sub.rglob("api.json"):
                path=entry.resolve()
                assert path.is_relative_to(root.resolve())
                raw=path.read_bytes()
                inventory[label+"/"+path.relative_to(root).as_posix()]=hashlib.sha256(raw).hexdigest()
                ledger=json.loads(raw.decode("utf-8-sig"))
                for receipt in ledger.get("receipts",[]):
                    key=receipt.get("request_hash")
                    if key not in look_for:
                        continue
                    matches[key]+=1
                    if not (ledger.get("calls")==1 and not ledger.get("blocked_unknown") and not ledger.get("unknown_reserved_tokens")
                            and receipt.get("status")=="COMPLETE" and receipt.get("http_status")==200 and receipt.get("dry_run") is False
                            and receipt.get("automatic_retry") is False and not receipt.get("budget_overrun")
                            and receipt.get("wire_response_file") and receipt["usage"]["total_tokens"]==ledger.get("used_tokens")):
                        continue
                    req=io.Request.build("after",s.load(path.parent/"REQUEST.json"))
                    assert req.key==key and req.reserve==receipt["reserved_tokens"]
                    backend.index[key][receipt["response_sha256"]]=(path.parent,receipt)
    return dict(journals=len(inventory),journal_inventory_sha256=e.core.digest(inventory),matched_receipts=dict(matches))


class Closed:
    def wire(self,row,seed,fee):
        assert seed and fee["request"]
        return None

    def read(self,row,public,cards,prior):
        assert len(prior)==3
        return [],[],[]


def remaining(row,public,seed,rec,value):
    c=row["case"]
    owned=e.owned_choice(c,public,seed,value)
    obs=p.b.entry.decide(c,public,seed,{"decision":owned},p.b.entry.evidence(public,seed),["full"])["full"]["decision"]
    base=p.b.parent.decide(c,public,seed,obs,["phase_aware"])["phase_aware"]["decision"]
    assert len(rec["charges"])==2 and [v["stage"] for v in rec["charges"]]==["before","judge"]
    charged=[*rec["charges"],dict(stage="after",request=rec["pending"]["request"],response="analytical-bound",reserve=rec["pending"]["reserve"],tokens=0)]
    outcome,extra,_=e.retained.decide(row,public,seed,base,charged,rec["seed_charge"],Closed(),"early_repair")
    assert not extra
    return outcome["decision"]


def fake_final(req,mode):
    if mode=="invalid":
        return wire_probes.fixture("{incomplete")
    if mode=="incumbent":
        return wire_probes.fixture({"selected":"incumbent"})
    payload=json.loads(req.body["messages"][-1]["content"])
    output=dict(selected="alternative",reason="Both quoted source windows distinguish the two observed actions.")
    for side,step in payload["candidate_steps"].items():
        for handle,source in payload["source_windows"].items():
            quote=source["text"].strip()[:160]
            if source["step"]==step and len(quote)>=4:
                output[side+"_span"],output[side+"_quote"]=handle,quote
                break
    return wire_probes.fixture(output)


def recover():
    specs=s.load(f.OUT/"RECOVERY_PROTOCOL.json")
    wanted=targets()
    assert s.sha(f.OUT/"RECOVERY_PROTOCOL.json")==s.load(f.OUT/"RECOVERY_PROTOCOL_FROZEN.json")["sha256"]
    assert specs["script_sha256"]==s.sha(Path(__file__)) and specs["targets"]==wanted
    cases={r["case"]:r for r in f.verify()}
    sealed={r["case"]:r["arms"][f.u.PARTIAL] for r in pending_records()}
    analyses={}
    with s.offline(),tempfile.TemporaryDirectory(dir=f.OUT) as tmp:
        backend=f.parent.ProposalSources()
        report=collect(backend,{v["request"] for v in wanted.values()})
        for cid,required in wanted.items():
            row,rec=cases[cid],sealed[cid]
            public=s.public_case(row)
            seed=e.executable_seed(io.Session(backend).ask(io.Request.build("seed",io.public_messages(public,row["group"],"seed"))),public)
            i=rec["proposal"]
            assert seed and rec["head"]=="direct" and type(i) is int and i in p.b.registry(public)
            alternative=dict(agent=p.b.registry(public)[i]["recorded_speaker"],step=i)
            if len(backend.index.get(required["request"],{}))==1:
                actual=f.deploy(row,public,Path(tmp)/cid/"found",backend,f.u.PARTIAL)
                assert "pending" not in actual
                analyses[cid]=dict(physical_completion=True,decisions=[actual["decision"]],request=required["request"],
                                   receipt=actual["charges"][-1])
                continue
            reachable=[]
            for possible in (rec["incumbent"],alternative,None):
                final=remaining(row,public,seed,rec,possible)
                if final not in reachable:
                    reachable.append(final)
            footprints={}
            for mode in ("invalid","incumbent","alternative"):
                def exchange(n,req):
                    if req.key==required["request"]:
                        assert n==3 and req.stage=="after" and req.reserve==required["reserve"]
                        return fake_final(req,mode)
                    return backend(n,req)
                actual=f.deploy(row,public,Path(tmp)/cid/mode,exchange,f.u.PARTIAL)
                assert actual["decision"] in reachable and len(actual["charges"])==3
                footprints[mode]=actual["decision"]
            analyses[cid]=dict(physical_completion=False,decisions=reachable,request=required["request"],
                                synthetic_checks=footprints,reserved=required["reserve"])
    s.save(f.OUT/"RECOVERY_FROZEN.json",dict(**report,per_case=analyses,predictions_sha256=specs["predictions_sha256"],
        protocol_sha256=s.sha(f.OUT/"RECOVERY_PROTOCOL.json"),remote_calls=0))
    s.save(f.OUT/"RECOVERY_FROZEN_SHA.json",dict(sha256=s.sha(f.OUT/"RECOVERY_FROZEN.json")))
    print(dict(scanned=report["journals"],matches=sum(report["matched_receipts"].values()),targets=len(wanted)))


def grade():
    from score import parser,exported
    rows=f.verify()
    done=s.load(f.OUT/"DONE.json")
    assert done["score_sha256"]==s.sha(f.OUT/"SCORES.json")
    recovered=s.load(f.OUT/"RECOVERY_FROZEN.json")
    assert s.sha(f.OUT/"RECOVERY_FROZEN.json")==s.load(f.OUT/"RECOVERY_FROZEN_SHA.json")["sha256"]
    formal,pin=parser()
    assert pin==s.load(f.OUT/"SCORES.json")["official_scorer_sha256"]
    pending=recovered["per_case"]
    all_sources={r["case"]:r for r in s.load(p.b.B.FACTS/"COHORT.json")}
    possible={k:set() for k in pending}
    widths=range(max((len(v["decisions"]) for v in pending.values()),default=0))
    with tempfile.TemporaryDirectory(dir=f.OUT) as tmp:
        for i in widths:
            choices={r["case"]:pending[r["case"]]["decisions"][i] if r["case"] in pending and i<len(pending[r["case"]]["decisions"]) else None for r in rows}
            decoded=exported(formal,Path(tmp),"reachable_"+str(i),rows,choices)
            for cid,v in pending.items():
                if i>=len(v["decisions"]):
                    continue
                source=all_sources[cid]
                assert s.sha(source["source"])==source["source_sha256"]
                truth=formal.read_actual_data(source["source"])
                possible[cid].add((decoded[cid].get("predicted_agent"),decoded[cid].get("predicted_step"))==tuple(truth))
    seen=s.load(f.OUT/"WIRE_COVERAGE.json")
    low=seen["completed_joint"]+sum(v=={True} for v in possible.values())
    high=seen["completed_joint"]+sum(True in v for v in possible.values())
    s.save(f.OUT/"RECOVERY_BOUNDS.json",dict(original_completed=seen["completed"],known_completed_joint=seen["completed_joint"],
        physically_recovered=sum(v["physical_completion"] for v in pending.values()),unknown=len(pending)-sum(v["physical_completion"] for v in pending.values()),
        reachable_joint_lower=low,reachable_joint_upper=high,always_miss=sum(v=={False} for v in possible.values()),
        always_hit=sum(v=={True} for v in possible.values()),grade_depends_on_reply=sum(len(v)==2 for v in possible.values()),
        physical_new_calls=0,conditional_on="Completed final response processed by the frozen native two-candidate registration. "
        "Missing replies have no measured decision; reachable bounds are not an accuracy result. Unknown transactions must be reconciled.",
        frozen_sha256=s.sha(f.OUT/"RECOVERY_FROZEN.json")))
    print(dict(low=low,high=high,always_miss=sum(v=={False} for v in possible.values()),depends=sum(len(v)==2 for v in possible.values())))


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prepare","recover","score"))
    cmd=cli.parse_args().phase
    if cmd=="score":
        sys.path.insert(0,str(e.HERE.parent/"who_observed_requirements_20261118"))
    {"prepare":prepare,"recover":recover,"score":grade}[cmd]()

"""Test reallocation of duplicate excerpt bytes through the frozen Who&When entry point."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, monotonic
from unittest.mock import patch

import windows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("COREX_COVERAGE_OUT", ROOT/"runs/who_unexplained184_20261119_01")).resolve()
PRIOR = Path(os.environ.get("COREX_HIDDEN_OUT",ROOT/"runs/who_seed_contest184_20261119_01")).resolve()
SUPPORT = Path(os.environ.get("COREX_WHO_PRIOR_SCRIPTS",
    HERE/"support" if (HERE/"support/trace_banks.py").is_file() else HERE.parent/"who_review_stability_20261119")).resolve()
sys.path.insert(0,str(SUPPORT))
from trace_banks import KIT, deployed, load, seal, sha
from observe import observe
import run_trial
from execution import inference_boundary


ENGINE = deployed.study.a
MASK = PRIOR/"no_task_answer"
DRAWS = ("A","C")
CELLS = tuple(draw+"_"+mode for draw in DRAWS for mode in windows.MODES)+("F_parent","F_linked")


def raw_sha(value):
    return hashlib.sha256(value).hexdigest()


def code_pins():
    return {p.name:sha(p) for p in (HERE/"windows.py",HERE/"study.py",SUPPORT/"run_trial.py",
        SUPPORT/"source_retention.py",SUPPORT/"trace_banks.py",SUPPORT/"observe.py")}


def prefix_key(parent,req,body):
    return raw_sha(json.dumps([parent,req,body],separators=(",",":")).encode())


def metadata():
    hidden=load(PRIOR/"PROTOCOL.json")
    frozen=load(PRIOR/"PROTOCOL_FROZEN.json")
    assert frozen["sha256"]==sha(PRIOR/"PROTOCOL.json")
    p=load(MASK/"inputs/protocol.json")
    assert sha(MASK/"inputs/public.json")==p["public_sha256"]==hidden["masked_public_sha256"]
    assert sha(MASK/"inputs/cohort.json")==p["cohort_sha256"]==hidden["cohort_sha256"]
    return p


def plan():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=metadata()
    f={g:sha(PRIOR/(g+"_control")/"wire_bank/historical/receipts.json") for g in DRAWS}
    body=dict(cells=list(CELLS), archived_seed_draws=list(DRAWS), fresh_seed_draw="F", inputs=protocol, prior_sha256=sha(PRIOR/"PROTOCOL.json"),
        parent_results={g:sha(PRIOR/(g+"_control")/"COORDINATES.json") for g in DRAWS},prior_receipts=f,code=code_pins(),
        task="Predict the responsible agent and zero-based step on all 184 official trajectories. Task answer is hidden before inference; no attribution labels, correctness or earlier scores can enter a route or a request. Cases were used in development. A and C are independently sampled original seeds with archived full comparator continuations. F is a newly sampled whole parent/candidate pair from a blank model-response bank.",
        treatment="Change only the original relation expert's before request. Merge overlapping head/tail excerpts from the same event. Preserve every original event character it could see. Spend the released serialized-byte allowance on authentic, previously unseen coordinates from listed events; favor visits to unrepresented actions and limit concentration within an event. Linked ranks passages by their shared terms with the task, observed terminal events and other turns. The language model instructions, downstream reader, executor and adjudicator are the original deployed ones.",
        controls="Parent: no change. Fold: remove overlaps and stop. Chronological: refill under the same cap and breadth rule, selecting source chunks in chronological order. Linked: same refill with evidence-linked ranking. All cells re-run the native dynamic cohort scheduler; budget saved may affect which subsequent cases are reviewed.",
        decision="Primary metric official text joint/184. Qualify for further testing as an improvement only if linked is strictly above its own parent in A, C and F, and combined over A/C strictly above chronological and fold. Also report every phase/subset, wins/losses per task, unregistered alternatives, paired bootstrap by official question family, rule calls and logical usage. Never choose cases from labels. Report the 136-task development evaluation separately; no novel-task generalization claim.",
        accounting="Each cell pays logical exact tokens and calls from the frozen per-phase and per-case caps. A/C/F never share model responses. Within a draw, a real stored response can serve a cell only when case, role, exact request bytes and all earlier case requests and responses match. Any unmatched suffix uses new DeepSeek Flash calls, with durable pre-dispatch receipts; incomplete dispatches never retried. A/C condition on real archived original prefixes. The F comparison samples independently of both.",
        promotion_requires_all_cells=True,model="deepseek-flash",thinking="disabled",actual_cny=None)
    seal(OUT/"PROTOCOL.json",body)
    seal(OUT/"PROTOCOL_FROZEN.json",dict(sha256=sha(OUT/"PROTOCOL.json")))


def checked():
    p=load(OUT/"PROTOCOL.json")
    assert p["code"]==code_pins() and p["cells"]==list(CELLS) and p["inputs"]==metadata()
    assert sha(OUT/"PROTOCOL.json")==load(OUT/"PROTOCOL_FROZEN.json")["sha256"]
    return p


class Archive:
    def __init__(self, draw, protocol):
        self.entries={}
        if draw=="F":
            return
        bank=PRIOR/(draw+"_control")/"wire_bank/historical"
        assert sha(bank/"receipts.json")==protocol["prior_receipts"][draw]
        trail={}
        for item in sorted(load(bank/"receipts.json"),key=lambda r:(r["case"],r["ordinal"])):
            c, pos, req, body=(item[k] for k in ("case","ordinal","request","response"))
            parent=trail.get(c,"root")
            req_body=(bank/"requests"/(req+".json")).read_bytes()
            response=(bank/"responses"/(body+".json")).read_bytes()
            assert raw_sha(req_body)==req and raw_sha(response)==body
            provider=json.loads(response)
            assert (provider["id"],provider["usage"],provider["model"])==(item["response_id"],item["usage"],"deepseek-flash")
            assert item["status"]=="COMPLETE" and item["http_status"]==200 and not item["dry_run"] and not item["automatic_retry"]
            self.entries[(c,pos,parent,req)] = (req_body,response)
            trail[c]=prefix_key(parent,req,body)


class Received:
    def __init__(self,draw,archive,replay):
        self.draw,self.archive,self.replay=draw,archive,replay
        self.history={}
        self.calls=[]

    def for_case(self,case):
        def send(ordinal,req):
            prior=self.history.setdefault(case,{})
            parent=prior[ordinal-1]["next"] if ordinal else "root"
            case_key=(case,ordinal,parent,req.key)
            if case_key in self.archive.entries:
                request,raw=self.archive.entries[case_key]
                assert request==ENGINE.e.core.canonical(req.body).encode()
                origin="archived"
            else:
                physical=prefix_key(parent,req.stage,req.key)
                folder=OUT/"bank"/self.draw/case/physical
                slot=folder/f"slot_{ordinal:02d}"
                transport=ENGINE.e.durable.AuditedExchange(folder,ENGINE.e.http_library(),timeout=150)
                if self.replay:
                    sole,=slot.glob("attempt_*/api.json")
                    raw=transport.existing(sole,req)
                    assert raw is not None
                    assert load(slot/"REQUEST.json")==dict(messages=req.body["messages"])
                else:
                    deadline=monotonic()+180
                    while True:
                        try:
                            raw=transport(ordinal,req)
                            break
                        except ENGINE.e.durable.ActiveSlot:
                            if monotonic()>deadline:
                                raise
                            sleep(0.4)
                origin=physical
            rh=raw_sha(raw)
            reply=json.loads(raw)
            row=dict(case=case,ordinal=ordinal,stage=req.stage,parent=parent,request=req.key,response=rh,
                next=prefix_key(parent,req.key,rh),reserve=req.reserve,tokens=reply["usage"]["total_tokens"],
                origin=origin,response_id_sha256=raw_sha(reply["id"].encode()))
            if ordinal in prior:
                assert prior[ordinal]==row
            else:
                assert ordinal==len(prior)
                prior[ordinal]=row
                self.calls.append(row)
            return raw
        return send


@contextmanager
def intervention(mode,public,notes):
    original=ENGINE.p.RecordingReviews.generate
    def generate(obj,folder,request,output=2048):
        if Path(folder).name!="before":
            return original(obj,folder,request,output)
        case=next(p.name for p in (Path(folder),*Path(folder).parents) if p.name in public)
        changed,note=windows.extend(request,public[case]["history"],mode)
        old=ENGINE.io.Request.build("before",request)
        new=ENGINE.io.Request.build("before",changed)
        assert 0<=old.reserve-new.reserve==note["before_bytes"]-note["after_bytes"]
        assert (new.body["temperature"],new.body["max_tokens"],new.body["model"])==(0,2048,"deepseek-flash")
        key=case,old.key
        entry=dict(case=case,parent_request=old.key,request=new.key,**note)
        value=original(obj,folder,changed,output)
        entry["alternative_step"]=value.get("alternative_step")
        if key in notes:
            assert notes[key]==entry
        notes[key]=entry
        return value
    with patch.object(ENGINE.p.RecordingReviews,"generate",generate):
        yield


def preflight():
    p=checked()
    public=load(MASK/"inputs/public.json")
    assert len(public)==184 and all(not obj["reference_task_answer"] for obj in public.values())
    summary={}
    for draw in DRAWS:
        archive=Archive(draw,p)
        result={m:[] for m in windows.MODES}
        for (case,ordinal,parent,key),(body,_) in archive.entries.items():
            req=json.loads(body)
            if req["messages"][0]["content"].startswith("You are the relation expert investigating"):
                request=dict(messages=req["messages"])
                for mode in windows.MODES:
                    changed,note=windows.extend(request,public[case]["history"],mode)
                    now=json.loads(changed["messages"][-1]["content"])
                    assert all(v==now[k] for k,v in json.loads(request["messages"][-1]["content"]).items() if k!="original_events")
                    original_windows=windows.visible(json.loads(request["messages"][-1]["content"]),public[case]["history"])
                    new_windows=windows.visible(now,public[case]["history"])
                    assert all(any(l<=a and b<=r for l,r in new_windows[i]) for i,w in enumerate(original_windows) for a,b in w)
                    assert ENGINE.io.Request.build("before",changed).reserve<=ENGINE.io.Request.build("before",request).reserve
                    result[mode].append(dict(case=case,original=key,request=ENGINE.io.Request.build("before",changed).key,**note))
        expected=sum(q["stage"]=="before" for x in load(PRIOR/(draw+"_control")/"COORDINATES.json") for q in x["charges"])
        assert len(result["parent"])==expected
        summary[draw]=result
    seal(OUT/"PREFLIGHT.json",summary)
    print("Verified real baseline proposal requests", {d:len(x["parent"]) for d,x in summary.items()},flush=True)


@contextmanager
def public_inference(replay):
    restricted=(KIT/"inputs/public.json",KIT/"scoring",KIT/"historical",KIT/"expected",KIT/"output",
                PRIOR/"scoring",OUT/"HISTORICAL_COVERAGE.json",OUT/"HISTORICAL_CANDIDATES.json")
    active=[True]
    def guard(event,args):
        if active[0] and event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).absolute()
            if any(path.is_relative_to(p) for p in restricted):
                raise PermissionError("Inference cannot read answers, attribution labels or stored evaluation results")
    sys.addaudithook(guard)
    try:
        with inference_boundary(MASK,MASK,"replay" if replay else "live"):
            yield
    finally:
        active[0]=False


def execute(cell,destination,replay):
    p=checked()
    draw,mode=cell.split("_",1)
    assert cell in CELLS
    destination.mkdir(parents=True,exist_ok=True)
    seal(destination/"PROTOCOL.json",p)
    inputs=metadata()
    rows=load(MASK/"inputs/cohort.json")
    public=load(MASK/"inputs/public.json")
    received=Received(draw,Archive(draw,p),replay)
    captured,notes={},{}
    engine=ENGINE
    with public_inference(replay), intervention(mode,public,notes),observe(engine,captured):
        base,schedule=deployed.execute(rows,public,received.for_case,destination,inputs["phases"],inputs["work_identity"])
    reference=[dict(case=r["case"],**base[r["case"]]) for r in rows]
    seal(destination/"predictions.json",reference)
    seal(destination/"schedule.json",schedule)
    for item in reference:
        c=item["case"]
        assert item["charges"]==captured[c]["charges"]
        captured[c]["stages"]["terminal"]=item["decision"]
        captured[c]["citations"]["terminal"]=item["citation"]
        assert len(received.history[c])==len(item["charges"])
        assert all(received.history[c][k]["response"]==s["response"] for k,s in enumerate(item["charges"]))
    with patch.object(run_trial,"OUT",destination),patch.object(run_trial,"KIT",MASK):
        run_trial.predict("retained",captured,destination)
    candidates=load(destination/"retained/PREDICTIONS.json")
    assigned={c:[] for c in public}
    for q in notes.values():
        if any(s["request"]==q["request"] for s in base[q["case"]]["charges"]):
            assigned[q["case"]].append(q)
    records=[]
    for row in candidates:
        c=row["case"]
        assert len(assigned[c])<=1
        records.append(dict(case=c,group=row["group"],phase=row["phase"],seed=captured[c]["stages"]["seed"],
            final=row["arms"]["full"]["decision"], terminal=row["arms"]["control"]["decision"],
            stages=captured[c]["stages"], review=captured[c]["review"] and captured[c]["review"]["pair"],
            proposal=assigned[c][0] if assigned[c] else None, charges=row["charges"]))
    if mode=="parent" and draw in DRAWS:
        native=load(PRIOR/(draw+"_control")/"COORDINATES.json")
        assert all((r["seed"],r["final"],r["charges"])==(old["seed"],old["final"],old["charges"]) for r,old in zip(records,native,strict=True))
        assert all(x["origin"]=="archived" for x in received.calls)
    if draw=="F":
        assert all(x["origin"]!="archived" for x in received.calls)
    seal(destination/"CASES.json",records)
    seal(destination/"METERS.json",sorted(received.calls,key=lambda x:(x["case"],x["ordinal"])))
    seal(destination/"SEALED.json",{n:sha(destination/n) for n in ("CASES.json","METERS.json","predictions.json","schedule.json")})
    print(cell,"verified" if replay else "complete",len(records),len(received.calls),flush=True)


def cell_run(cell,replay):
    if not replay:
        from dotenv import dotenv_values
        cfg=dotenv_values(os.environ.get("COREX_ENV_FILE",ROOT/".env"),encoding="utf-8-sig")
        assert (cfg.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/") in ("https://api.deepseek.com/v1","https://api.deepseek.com")
        assert (cfg.get("DEEPSEEK_MODEL") or "deepseek-flash")=="deepseek-flash"
        key=cfg.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("Set the evaluation credential before a live run")
        os.environ["DEEPSEEK_API_KEY"]=key
    dest=OUT/("offline" if replay else "cells")/cell
    with ENGINE.e.durable.locked(dest):
        if (dest/"SEALED.json").exists():
            assert all(sha(dest/n)==h for n,h in load(dest/"SEALED.json").items())
        else:
            attempts=dest/"attempts"
            attempts.mkdir(exist_ok=True)
            attempt=attempts/f"run_{len(list(attempts.iterdir())):03d}"
            attempt.mkdir()
            execute(cell,attempt,replay)
            manifest=load(attempt/"SEALED.json")
            for n,h in manifest.items():
                assert seal(dest/n,load(attempt/n))==h
            seal(dest/"NATIVE_SOURCE.json",dict(attempt=attempt.name,manifest=sha(attempt/"SEALED.json")))
            seal(dest/"SEALED.json",manifest)
        if replay and (OUT/"cells"/cell/"SEALED.json").exists():
            assert load(dest/"SEALED.json")==load(OUT/"cells"/cell/"SEALED.json")


def batch(mode,workers):
    assert 1<=workers<=len(CELLS)
    def run_one(cell):
        parent=OUT/("offline" if mode=="replay" else "cells")
        if (parent/cell/"SEALED.json").exists():
            assert all(sha(parent/cell/n)==h for n,h in load(parent/cell/"SEALED.json").items())
            return 0
        parent.mkdir(exist_ok=True)
        with (parent/(cell+".log")).open("a",encoding="utf8") as log:
            return subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"study.py"),mode,"--cell",cell],
                                  stdout=log,stderr=log).returncode
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(run_one,c):c for c in CELLS}
        exits={}
        for future in as_completed(tasks):
            c=tasks[future]
            exits[c]=future.result()
            print(c,exits[c],flush=True)
    if any(exits.values()):
        raise RuntimeError(f"Incomplete study cells: {exits}")


def init_fresh(release,old):
    # These two public protocol files and the existing attribution kit suffice for a new F draw.
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("Use an empty directory for the independently sampled run")
    OUT.mkdir(parents=True,exist_ok=True)
    PRIOR.mkdir(parents=True,exist_ok=True)
    for name in ("PROTOCOL.json","PROTOCOL_FROZEN.json"):
        seal(PRIOR/name,load(old/name))
        seal(OUT/name,load(release/name))
    public=load(KIT/"inputs/public.json")
    rows=load(KIT/"inputs/cohort.json")
    assert all(set(v)=={"question","reference_task_answer","history"} for v in public.values())
    inputs=MASK/"inputs"
    inputs.mkdir(parents=True,exist_ok=True)
    data={c:dict(v,reference_task_answer="") for c,v in public.items()}
    payload=dict(load(KIT/"inputs/protocol.json"),public_sha256=seal(inputs/"public.json",data),cohort_sha256=seal(inputs/"cohort.json",rows))
    seal(inputs/"protocol.json",payload)
    checked()
    print("Independent F draw initialized for",len(rows),"tasks",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("plan","preflight","live","replay","init-fresh"))
    cli.add_argument("--cell",choices=CELLS)
    cli.add_argument("--workers",type=int,default=8)
    cli.add_argument("--release",type=Path)
    cli.add_argument("--previous-protocol",type=Path)
    args=cli.parse_args()
    if args.stage=="plan":
        plan()
    elif args.stage=="init-fresh":
        if not args.release or not args.previous_protocol:
            cli.error("Provide the current release and previous protocol directories")
        init_fresh(args.release,args.previous_protocol)
    elif args.stage=="preflight":
        preflight()
    elif args.cell:
        cell_run(args.cell,args.stage=="replay")
    else:
        batch(args.stage,args.workers)

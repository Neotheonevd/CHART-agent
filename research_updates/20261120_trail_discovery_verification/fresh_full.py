"""Two new end-to-end TRAIL draws from the pinned public trace, with the original online teammate."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import challenge
import run_study as base
from run_study import io, p
OUT = base.OUT / "fresh_full"
DRAWS = ("O","P")
STAGES = ("discover","direct","graph","challenge")


def parents():
    return {name:io.sha(HERE/name) for name in ("FRESH_METHOD.md","fresh_full.py","challenge.py","policy.py")}


def register():
    front, _, _ = base.target_inputs.trail_context()
    native = front.protocol(io.TRAIL)
    prior = io.read(io.TRAIL/"PROTOCOL_FROZEN.json")["sha256"]
    assert len(native["cases"])==117
    io.save(OUT/"FRESH_PROTOCOL.json",dict(code=parents(), prior_result=io.sha(base.OUT/"NUMERIC.json"),
        prior_commit=io.read(base.OUT/"LOCAL_sealed.json")["revision"], native=prior, draws=DRAWS,
        ordered_public_blobs=[r["raw_blob"] for r in native["cases"]], stage_order=list(STAGES),
        transport=io.sha(Path(io.__file__)), resource=dict(per_route_slots=7,per_route_tokens=360000,edits=3)))
    print("Registered two complete fresh seven-call comparisons",flush=True)


@contextmanager
def sealed_labels(api,live):
    blocked = [base.OUT/p for p in ("LOCAL_CASES.json","PREDICTION_COORDS.json","NUMERIC.json","independent")]
    blocked += [OUT/p for p in ("FRESH_CASES.json","FRESH_RESULTS.json","FRESH_COORDS.json","independent")]
    enabled = [True]
    def hook(event,args):
        if enabled[0] and event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).absolute()
            if any(path.is_relative_to(b) for b in blocked):
                raise PermissionError("Grading records are sealed during generation")
    sys.addaudithook(hook)
    try:
        with base.old.blinded(api,live):
            yield
    finally:
        enabled[0]=False


def execute_case(live, api, front, row, draw, state, tax, blocked):
    c=row["case"]
    area=OUT/("live" if live else "replay")/draw
    dest=area/"cases"/(c+".json")
    if dest.exists():
        saved=io.read(dest)
        assert saved["incoming"]==io.key(state)
        return saved["feedback"]
    events=front.events_for(io.RAW_TRAIL,row)
    trace=base.target_inputs.trace_for("trail",c)
    positions={r["identifier"]:i for i,r in enumerate(trace.events)}
    cats=tax["categories"]
    public=area/"events"/(c+".json")
    io.save(public,events)
    gate=front.Gate(OUT/"native_bank",draw,c,blocked,live)
    result=front.execute_native(area/"peer",{"case":c,"file":str(public.resolve())},gate,state,False)
    def pair_list(pred):
        return [list(v) for v in sorted({(e["location"],e["category"]) for e in pred["errors"]})]
    peer=pair_list(result["full"]["prediction"])
    floor=pair_list(result["local_floor"]["prediction"])
    root=area/"peer/cases"/c
    ordered={}
    for role,i in (*front.FRONT_STAGES,("full",2)):
        f=root/role/f"call_{i:02d}"/"CACHE.json"
        if f.exists():
            ordered[role+str(i)]=io.read(f)
    assert len(ordered)<=7
    five=[role+str(i) for role,i in base.target_inputs.NATIVE_STAGES]
    history=[ordered[k] for k in five if k in ordered]
    amount=lambda row: row["tokens"]+row["liability"]
    assert sum(map(amount,ordered.values()))<=base.old.CAP
    available=base.old.CAP-sum(map(amount,history))
    eligible=len(history)==5 and all(m["status"]=="COMPLETE" and m.get("valid",True) for m in history)
    found, extra, verify, charges, actions=[],[],{},{},{}
    if eligible:
        fifth=root/"full/call_00"
        payload=json.loads(io.read(fifth/"REQUEST.json")["messages"][1]["content"])
        floor=[list(x) for x in sorted({(e["location"],e["category"]) for e in payload["draft"] if e["category"] in cats})]
        additional=io.read(fifth/"RESULT.json").get("additional_candidates",[])
        extra=[list(x) for x in sorted({(e["location"],e["category"]) for e in additional if isinstance(e,dict)
                      and e.get("location") in positions and e.get("category") in cats})]
        rows=base.source.exposure(trace)
        view=dict(sources=rows,categories=cats,definitions=tax["definitions"])
        def ask(stage,prompt,packet,remaining):
            answer,meter=io.call(api,OUT/"wire"/draw/c/stage,prompt,packet,live,remaining)
            assert meter["debit"]<=remaining
            charges[stage]=meter
            return answer
        def bind(event,quote):
            return base.source.locate(dict(event=event,quote=quote),trace,rows)
        found=p.ordered_pairs(ask("discover",p.DISCOVERY,view,available),trace,cats)
        after=available-charges["discover"]["debit"]
        draft={f"D{i}":v for i,v in enumerate(floor)}
        mixed=p.make_pool(floor,found,extra,positions,cats,c+draw)
        discoveries=p.make_pool(floor,found,[],positions,cats,c+draw)
        order=["direct","graph","challenge"]
        rotation=int(io.key([c,draw,"last_three"])[-2:],16)%3
        for kind in order[rotation:]+order[:rotation]:
            pool=discoveries if kind=="challenge" else mixed
            packet=dict(view,draft=p.public_pairs(draft,positions),offers=p.public_pairs(pool,positions))
            prompt=challenge.PROMPT if kind=="challenge" else p.REVIEW+(p.INDEPENDENT if kind=="direct" else p.CONTEST)
            reply=ask(kind,prompt,packet,after)
            if kind=="challenge":
                check=challenge.assess(reply,pool,positions,bind,p.distinct)
                verify[kind]=dict(offers=pool,cases=check)
                for mode in ("challenge","no_veto","no_priority","positive_only","unbound"):
                    actions[mode]=challenge.decide(floor,found,pool,check,mode)
            else:
                checks=p.read_verdicts(reply,pool,draft,positions,bind)
                values, accepted=p.edits(draft,pool,checks)
                verify[kind]=dict(offers=pool,cases=checks,accepted=accepted)
                actions[kind]=values
    for name in ("direct","graph","challenge","no_veto","no_priority","positive_only","unbound"):
        actions.setdefault(name,floor)
    new=[v for v in found if v not in floor]
    for n in (1,2,3):
        actions["blind"+str(n)]=sorted(floor+new[:n])
    actions.update(peer=peer,floor=floor)
    data=dict(incoming=io.key(state),eligible=eligible,feedback=result["full"]["feedback"],prefix=history,
              native=ordered,tail=charges,proposals=found,extra=extra,check=verify,outputs=actions)
    if not live:
        assert data==io.read(OUT/"live"/draw/"cases"/(c+".json"))
    io.save(dest,data)
    return data["feedback"]


def run(live, workers):
    spec=io.read(OUT/"FRESH_PROTOCOL.json")
    assert spec["code"]==parents()
    api=io.enable_wire(live)
    front, _, tax=base.target_inputs.trail_context()
    public=front.protocol(io.TRAIL)
    assert [r["raw_blob"] for r in public["cases"]]==spec["ordered_public_blobs"]
    import projection
    states={d:{} for d in DRAWS}
    history={d:[] for d in DRAWS}
    with sealed_labels(api,live), ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0,117,8):
            batch=public["cases"][start:start+8]
            jobs=[(d,r) for r in batch for d in DRAWS]
            def work(job):
                d,row=job
                return execute_case(live,api,front,row,d,states[d],tax,set(public["unresolved_hashes"]))
            records=list(executor.map(work,jobs))
            for d in DRAWS:
                feedback=[f for (dd,_),rr in zip(jobs,records,strict=True) if dd==d for f in rr]
                new=projection.advance(states[d],feedback)
                history[d].append(dict(through=start+len(batch),feedback=len(feedback),parent=io.key(states[d]),child=io.key(new)))
                states[d]=new
            print(("Fresh API" if live else "Wire replay"), start+len(batch),"/ 117, both draws",flush=True)
    io.save(OUT/("live" if live else "replay")/"LINEAGE.json",history)


def seal():
    spec=io.read(OUT/"FRESH_PROTOCOL.json")
    assert spec["code"]==parents()
    front,_,_=base.target_inputs.trail_context()
    public=front.protocol(io.TRAIL)
    tokens,counts,ids,digests=Counter(),Counter(),set(),{}
    prior=set()
    for path in (base.OUT/"wire").glob("*/*/*/slot_00/attempt_*/WIRE_RESPONSE_1.json"):
        prior.add(io.hash_bytes(io.read(path)["id"].encode()))
    assert len(prior)==1404
    assert io.sha(OUT/"live/LINEAGE.json")==io.sha(OUT/"replay/LINEAGE.json")
    for d in DRAWS:
        hashes=[]
        for row in public["cases"]:
            c=row["case"]
            rel=Path(d)/"cases"/(c+".json")
            h=io.sha(OUT/"live"/rel)
            assert h==io.sha(OUT/"replay"/rel)
            hashes.append(h)
            case=io.read(OUT/"live"/rel)
            for m in {x["hash"]:x for x in case["native"].values()}.values():
                counts["native_"+m["status"]]+=1
                if m["status"]!="COMPLETE":
                    tokens["unresolved_native"]+=m["liability"]
                    continue
                folder=OUT/"native_bank/wires"/d/c/m["hash"]
                receipt,=io.read(folder/"api.json")["receipts"]
                wire=io.read(folder/receipt["wire_response_file"])
                record(wire,m["tokens"],ids,prior,tokens,"native")
            for arm,m in case["tail"].items():
                counts["tail_"+m["status"]]+=1
                if m["status"]!="complete":
                    tokens["unresolved_tail"]+=m["debit"]
                    continue
                raw,=(OUT/"wire"/d/c/arm/"slot_00").glob("attempt_*/WIRE_RESPONSE_1.json")
                wire=io.read(raw)
                assert io.hash_bytes(wire["id"].encode())==m["id_hash"]
                record(wire,m["debit"],ids,prior,tokens,"tail")
        digests[d]=io.key(hashes)
    io.save(OUT/"FRESH_SEALED.json",dict(protocol=io.sha(OUT/"FRESH_PROTOCOL.json"),cases=digests,
        receipts=dict(counts),usage=dict(tokens),unique_new=len(ids),prior_response_ids_excluded=len(prior),
        online_lineage=io.sha(OUT/"live/LINEAGE.json")))
    print("Full fresh runs sealed",dict(counts),dict(tokens),flush=True)


def record(reply,charge,seen,prior,tokens,stage):
    h=io.hash_bytes(reply["id"].encode())
    assert h not in seen and h not in prior and reply["model"]=="deepseek-flash"
    seen.add(h)
    u=reply["usage"]
    assert charge==u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"]
    tokens[stage]+=charge
    for k in ("prompt_tokens","completion_tokens","total_tokens"):
        tokens[k]+=u[k]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("register","live","replay","seal"))
    cli.add_argument("--workers",type=int,choices=range(1,33),default=16)
    args=cli.parse_args()
    if args.action=="register":
        register()
    elif args.action=="seal":
        seal()
    else:
        run(args.action=="live",args.workers)

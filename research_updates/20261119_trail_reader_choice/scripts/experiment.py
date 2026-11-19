"""Run or replay the two original-source generations and charge shared requests to each arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ARMS={"order_flat":("order",False),"order_graph":("order",True),"manual_graph":("manual",True),
      "fitted_flat":("learned",False),"fitted_graph":("learned",True),"online_graph":("learned",True)}
ABLATIONS=("no_local_graph","no_reassignment","no_joint")


def load_code(parent):
    sys.path[:0]=[str(HERE),str(parent/"scripts")]
    global front,projection,claims,reader,judge,previous,read,save,sha,digest
    import front,projection,claims,reader,judge
    import verify_study as previous
    from indexed_portable import read,save,sha,digest


def check(kit,parent):
    p=read(kit/"PROTOCOL.json")
    assert sha(kit/"PROTOCOL.json")==read(kit/"REGISTERED.json")["sha256"]
    assert all(sha(parent/n)==v for n,v in p["parent_files"].items())
    assert sha(kit/"PAST_REPLY_HASHES.json")==p["previous_reply_ids"]
    spec=read(kit/"CANDIDATE.json")
    assert all(sha(kit/"scripts"/n)==v for n,v in spec["code"].items())
    assert sha(kit/"FIT.json")==spec["fit"] and spec["protocol"]==sha(kit/"PROTOCOL.json")
    return p,front.protocol(parent)


def native_arm(working,row,physical,gate,policy,schema,events,raw,tax):
    c=row["case"]
    branch="schema" if schema else "native"
    folder=working/physical/branch
    evfile=working/physical/"inputs"/(c+".json")
    if not evfile.exists():
        save(evfile,events)
    native=front.execute_native(folder,{"case":c,"file":str(evfile.resolve())},gate,policy,schema)
    directory=folder/"cases"/c
    meters={}
    for role,i in (*front.FRONT_STAGES,("full",2)):
        f=directory/role/f"call_{i:02d}"/"CACHE.json"
        if f.exists():
            m=read(f);meters[m["hash"]]=m
    sequence=list(meters)
    draft=projection.pairs(native["draft"]["prediction"])
    floor=projection.pairs(native["local_floor"]["prediction"])
    full=native["full"]
    v=projection.pairs(full["prediction"])
    info=dict(calls=sequence,policy=digest(policy),feedback=full["feedback"],error=bool(full.get("error")))
    paths=[directory/r/f"call_{i:02d}"/"RESULT.json" for r,i in front.FRONT_STAGES]
    if not all(f.is_file() for f in paths):
        return draft,floor,v,info,None,[],meters
    s=projection.sources(directory,events,raw)
    reads=projection.ordered_reads(s,policy)
    final=directory/"full/call_02/RESULT.json"
    edits=projection.peer_edits(s,reads,read(final) if final.exists() else {},tax["categories"])
    assert projection.restore_peer(edits,floor,events,tax["categories"])==v
    info.update(edits=edits,agenda=previous.pack_agenda(s))
    return draft,floor,v,info,s,reads,meters


def run_case(out,working,row,physical,state,fitted,tax,unknown,live,traces):
    c=row["case"]
    events=front.events_for(traces,row)
    raw=read(traces/(c+".json"))
    class MissingBank(BaseException):
        pass
    class Gate(front.Gate):
        def call(self,request,budget):
            try:
                return super().call(request,budget)
            except FileNotFoundError as exc:
                if not live:
                    raise MissingBank(str(exc)) from exc
                raise
    def gate():
        return Gate(out,physical,c,unknown,live)
    prediction,details,meters={},{},{}
    for branch in ("peer","schema_peer"):
        dr,fl,v,info,s,native_reads,used=native_arm(working,row,physical,gate(),state[branch],branch=="schema_peer",events,raw,tax)
        if "floor" in prediction:
            assert prediction["draft"]==dr and prediction["floor"]==fl
        prediction.update(draft=dr,floor=fl)
        prediction[branch]=v; details[branch]=info; meters.update(used)
    prefix=details["schema_peer"]["calls"][:6]
    remaining=front.native.CASE_TOKENS-sum(meters[h]["tokens"]+meters[h]["liability"] for h in prefix)
    def dispatch(request):
        answer,meter=gate().call(request,remaining)
        meters[meter["hash"]]=meter
        return answer,meter["hash"]
    feedback=[]
    shared={}
    if s is None:
        for name in ("anchor",*ARMS,*ABLATIONS):
            prediction[name]=fl
            if name not in ABLATIONS:
                details[name]=dict(calls=prefix,status="missing_prefix")
    else:
        intervals=s.intervals
        anchor=projection.descriptor(s,native_reads,tax)
        base=projection.descriptor(s,[],tax)
        req,_,_,_=claims.build(anchor,intervals,events,tax,"anchor")
        ans,h=dispatch(req)
        clean=claims.public_answer(ans,tax["categories"])
        prediction["anchor"],actions,_=claims.decide(anchor,intervals,events,tax,clean,"anchor")
        details["anchor"]=dict(calls=prefix+[h],answer=clean,actions=actions)
        plan,private=reader.prepare(s)
        retrieved={}
        def get(q):
            if q["id"] not in retrieved:
                retrieved[q["id"]]=reader.lookup(events,q,private[q["id"]],s.visible)
            return retrieved[q["id"]]
        shared=dict(plan=plan,base=base,anchor=anchor,intervals=intervals)
        selections={}; contexts={}; spent=set()
        for name,(method,graph) in ARMS.items():
            parent_state=state["online_graph"] if name=="online_graph" else fitted
            subset=tuple(reader.ranked(plan,method,parent_state))
            if subset not in selections:
                selections[subset]=reader.execute(plan,list(subset),get)
                contexts[subset]=judge.augment(base,selections[subset],events)
            record=selections[subset]
            d,tests,ends=contexts[subset]
            req,atoms=judge.request(d,intervals,events,tax,tests,ends,graph)
            ans,h=dispatch(req)
            clean=judge.public_answer(ans,tax)
            variant="graph" if graph else "flat"
            found,changed,counts=judge.decide(d,intervals,events,tax,clean,tests,ends,atoms,variant)
            prediction[name]=found
            details[name]=dict(calls=prefix+[h],selected=list(subset),answer=clean,changes=changed,counts=counts,
                               lookups=record["lookups"],characters=record["source_characters"])
            spent.add((record["lookups"],record["source_characters"]))
            if name=="fitted_graph":
                for ablation in ABLATIONS:
                    decode="flat" if ablation=="no_local_graph" else ablation
                    prediction[ablation]=judge.decide(d,intervals,events,tax,clean,tests,ends,atoms,decode)[0]
            if name=="online_graph":
                adopted={a["relation_id"] for a in changed}
                for t in record["tests"]:
                    feedback.append([reader.feature_keys(plan["pairs"][t["offer"]]),t["usable"],t["novel"] and t["offer"] in adopted])
        assert len(spent)==1 and next(iter(spent))[0]<=front.native.READ_SLOTS
        shared["purchased"]={str(k):v for k,v in sorted(retrieved.items())}
    for v in details.values():
        assert len(v["calls"])<=7 and sum(meters[h]["tokens"]+meters[h]["liability"] for h in v["calls"])<=360000
    result=dict(case=c,physical=physical,prediction=prediction,details=details,meters=meters,shared=shared,
                feedback={a:details[a]["feedback"] for a in ("peer","schema_peer")}|{"online_graph":feedback})
    save(working/"records"/physical/(c+".json"),result)
    return result["feedback"]


def run(kit,parent,traces,out,live,workers,draws):
    load_code(parent)
    p,base=check(kit,parent)
    front.lock_run(out,base)
    working=out/("reader_choice_live" if live else "reader_choice_replay")
    if (out/"CHOICE_SPEC.json").exists():
        assert read(out/"CHOICE_SPEC.json")==sha(kit/"PROTOCOL.json")
    else:
        save(out/"CHOICE_SPEC.json",sha(kit/"PROTOCOL.json"))
    tax=read(parent/"TAXONOMY.json")
    fitted=read(kit/"FIT.json")["policy"]
    for draw in draws:
        physical=p["draws"][draw]
        state={"peer":{},"schema_peer":{},"online_graph":fitted}
        lineage=[]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0,len(base["cases"]),8):
                group=base["cases"][start:start+8]
                def one(row):
                    return run_case(out,working,row,physical,state,fitted,tax,set(base["unresolved_hashes"]),live,traces)
                updates=list(pool.map(one,group))
                for arm,old in list(state.items()):
                    evidence=[f for case in updates for f in case[arm]]
                    successor=reader.fit(old,evidence) if arm=="online_graph" else projection.advance(old,evidence)
                    lineage.append(dict(draw=draw,through=start+len(group),arm=arm,parent=digest(old),state=successor,
                                        successor=digest(successor),observations=len(evidence)))
                    state[arm]=successor
                save(working/(draw+"_LINEAGE.json"),lineage)
                print("full comparisons",draw,start+len(group),"/",len(base["cases"]),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--traces",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--draw",choices=("I","J","both"),default="both")
    cli.add_argument("--workers",type=int,default=8)
    cli.add_argument("--live",action="store_true")
    args=cli.parse_args()
    assert 1 <= args.workers <= 32
    run(args.kit,args.parent,args.traces,args.out,args.live,args.workers,["I","J"] if args.draw=="both" else [args.draw])

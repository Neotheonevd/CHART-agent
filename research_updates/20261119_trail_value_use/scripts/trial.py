"""Run the original reader, verified-value comparison and its paired controls on GAIA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ARMS={"learned_legacy":("learned","legacy"),"canonical":("learned","sorted"),
      "literal_only":("learned","literal"),"bound":("learned","bound"),
      "hand_legacy":("manual","legacy"),"hand_bound":("manual","bound")}
ABLATIONS=("no_fields","no_values","no_nomination","no_transfer","no_joint","no_review","no_relations","no_local","permissive")
NAMES={"draft","floor","peer","schema_peer",*ARMS,*ABLATIONS}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert digest(read(path))==digest(value),path
        return
    temp=path.with_suffix(path.suffix+".pending")
    temp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":")),encoding="utf8")
    os.replace(temp,path)


def setup(kit,parent,reader):
    global previous,front,projection,chooser,judge,binding
    sys.path[:0]=[str(reader/"scripts"),str(parent/"scripts"),str(HERE)]
    import experiment as previous
    previous.load_code(parent)
    front,projection,chooser,judge=previous.front,previous.projection,previous.reader,previous.judge
    import binding
    p=read(kit/"PROTOCOL.json")
    assert all(sha(kit/"scripts"/n)==v for n,v in p["code"].items())
    assert all(sha(reader/n)==v for n,v in p["reader_files"].items())
    assert all(sha(parent/n)==v for n,v in p["parent_files"].items())
    reader_spec,base=previous.check(reader,parent)
    assert p["cases"]==reader_spec["cases"]==[r["case"] for r in base["cases"]]
    return p,base,read(parent/"TAXONOMY.json"),read(reader/"FIT.json")["policy"]


def context(shared, selected, events):
    purchased=shared["purchased"]
    readout=chooser.execute(shared["plan"],selected,lambda q:purchased[str(q["id"])])
    desc,tests,ends=judge.augment(shared["base"],readout,events)
    return desc,tests,ends,readout


def decode(arm, ctx, intervals, events, tax, answer, atoms, fields):
    desc,tests,ends,_=ctx
    def old(mode):
        return judge.decide(desc,intervals,events,tax,answer,tests,ends,atoms,mode)
    def new(mode):
        return binding.decide(desc,intervals,events,tax,answer,tests,ends,atoms,fields,mode)
    answer_set={arm:(old("graph") if ARMS[arm][1] in ("legacy","sorted") else new("bound"))}
    if arm=="bound":
        for mode in ABLATIONS:
            if mode=="permissive":
                answer_set[mode]=old("graph")
            elif mode=="no_local":
                answer_set[mode]=old("flat")
            else:
                answer_set[mode]=new(mode)
    return answer_set


def one_case(out, working, traces, row, draw, policies, fitted, tax, blocked, live):
    case=row["case"]
    path=working/"records"/draw/(case+".json")
    if path.exists():
        existing=read(path)
        assert existing["case"]==case and existing["draw"]==draw
        assert all(existing["details"][k]["policy"]==digest(policies[k]) for k in policies)
        return existing["feedback"]
    events=front.events_for(traces,row)
    raw=read(traces/(case+".json"))
    def gate():
        return front.Gate(out,draw,case,blocked,live)
    predictions={}; details={}; meters={}
    for name in ("peer","schema_peer"):
        dr,fl,v,info,s,_,used=previous.native_arm(working,row,draw,gate(),policies[name],name=="schema_peer",events,raw,tax)
        if "floor" in predictions:
            assert predictions["draft"]==dr and predictions["floor"]==fl
        predictions.update(draft=dr,floor=fl);predictions[name]=v
        details[name]=info;meters.update(used)
    prefix=details["schema_peer"]["calls"][:6]
    remaining=360000-sum(meters[h]["tokens"]+meters[h]["liability"] for h in prefix)
    shared={}
    if s is None:
        for n in (*ARMS,*ABLATIONS):
            predictions[n]=fl
            if n in ARMS:
                details[n]=dict(calls=prefix,status="missing_prefix")
    else:
        assert len(prefix)==6
        plan,private=chooser.prepare(s)
        selected={a:chooser.ranked(plan,a,fitted) for a in ("learned","manual")}
        purchased={}
        def fetch(q):
            ident=str(q["id"])
            if ident not in purchased:
                purchased[ident]=chooser.lookup(events,q,private[q["id"]],s.visible)
            return purchased[ident]
        for ids in selected.values():
            chooser.execute(plan,ids,fetch)
        shared=dict(plan=plan,purchased=purchased,base=projection.descriptor(s,[],tax),intervals=s.intervals)
        regions=binding.field_regions(events,raw)
        contexts={m:context(shared,ids,events) for m,ids in selected.items()}
        assert len({(v[3]["lookups"],v[3]["source_characters"]) for v in contexts.values()})==1
        for arm,(method,mode) in ARMS.items():
            ctx=contexts[method]
            desc,tests,ends,readout=ctx
            req,atoms,fields=binding.prepare(desc,s.intervals,events,tax,tests,ends,regions,mode)
            reply,meter=gate().call(req,remaining)
            h=meter["hash"]; meters[h]=meter
            answer=binding.parse(reply,tax,atoms) if mode in ("bound","literal") else judge.public_answer(reply,tax)
            results=decode(arm,ctx,s.intervals,events,tax,answer,atoms,fields)
            def mechanism(result):
                return dict(edits=result[1],counts=result[2])
            details[arm]=dict(calls=prefix+[h],selected=selected[method],answer=answer,lookups=readout["lookups"],
                              characters=readout["source_characters"],mechanism={n:mechanism(v) for n,v in results.items()})
            predictions.update({n:v[0] for n,v in results.items()})
    for d in details.values():
        assert len(d["calls"])<=7 and sum(meters[h]["tokens"]+meters[h]["liability"] for h in d["calls"])<=360000
    assert set(predictions)==NAMES
    feedback={a:details[a]["feedback"] for a in ("peer","schema_peer")}
    save(path, dict(case=case,draw=draw,shared=shared,details=details,predictions=predictions,meters=meters,feedback=feedback))
    return feedback


def run(args):
    p,base,tax,fitted=setup(args.kit,args.parent,args.reader)
    out=args.out
    save(out/"RUN_SPEC.json",dict(protocol=sha(args.kit/"PROTOCOL.json"),cases=p["cases"],draws=p["draws"]))
    working=out/("live" if args.live else "offline")
    blocked=set(base["unresolved_hashes"])
    for draw in p["draws"] if args.draw=="both" else [args.draw]:
        states={"peer":{},"schema_peer":{}}
        lineage=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0,len(base["cases"]),8):
                rows=base["cases"][start:start+8]
                updates=list(pool.map(lambda row:one_case(out,working,args.traces,row,draw,states,fitted,tax,blocked,args.live),rows))
                for name,old in list(states.items()):
                    data=[f for rec in updates for f in rec[name]]
                    new=projection.advance(old,data)
                    lineage.append(dict(draw=draw,through=start+len(rows),arm=name,parent=digest(old),state=new,
                                        successor=digest(new),observations=len(data)))
                    states[name]=new
                print(draw,start+len(rows),"/",len(base["cases"]),flush=True)
        save(working/(draw+"_LINEAGE.json"),lineage)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    for name in ("parent","reader","traces","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--draw",choices=("M","N","both"),default="both")
    cli.add_argument("--workers",type=int,default=8)
    cli.add_argument("--live",action="store_true")
    args=cli.parse_args()
    assert 1<=args.workers<=32
    run(args)

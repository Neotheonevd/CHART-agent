"""Sample or locally replay the complete matched GAIA comparisons from the first request."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import claims
import front
import projection
from indexed_portable import digest,read,save,sha


LEARNERS=("peer","schema_peer","own")
CANDIDATES={"native":(("matched","both","peer"),),
            "schema":(("both","both","schema_peer"),("anchor","anchor","schema_peer"),
                      ("own","both","own"),("frozen","both",None))}
ALTERNATES={"both_dropcheck_off":"accuse","both_addcheck_off":"withdraw","both_rules_off":"anchor","both_joint_off":"both"}


def record_result(source,desc,tax,mode,answer):
    pairs,actions,filters=claims.decide(desc,source.intervals,source.events,tax,answer,mode)
    return pairs,actions,filters


def one_case(out,working,traces,row,draw,policies,tax,unknown,can_send):
    case=row["case"]
    events=front.events_for(traces,row)
    raw=read(traces/(case+".json"))
    evfile=working/draw/"inputs"/(case+".json")
    front.save(evfile,events)
    item={"case":case,"file":str(evfile.resolve())}
    labels=tax["categories"]
    pred,details,contexts,policy_feedback={},{},{},{name:[] for name in LEARNERS}
    meters={}
    floors={}
    for branch,peer_name in (("native","peer"),("schema","schema_peer")):
        area=working/draw/branch
        gate=front.Gate(out,draw,case,unknown,can_send)
        native=front.execute_native(area,item,gate,policies[peer_name],branch=="schema")
        folder=area/"cases"/case
        save(folder/"PREDICTION.json",native)
        draft=projection.pairs(native["draft"]["prediction"])
        floor=projection.pairs(native["local_floor"]["prediction"])
        if floors:
            assert draft==floors["draft"] and floor==floors["floor"]
        floors={"draft":draft,"floor":floor}
        pred.update(floors)
        sequence=[]
        for role,index in (*front.FRONT_STAGES,("full",2)):
            slot=folder/role/f"call_{index:02d}"
            if (slot/"CACHE.json").exists():
                m=read(slot/"CACHE.json")
                meters[m["hash"]]=m
                sequence.append(m["hash"])
        peer=native["full"]
        pred[peer_name]=projection.pairs(peer["prediction"])
        policy_feedback[peer_name]=peer["feedback"]
        details[peer_name]=dict(calls=sequence,native_error=bool(peer.get("error")),policy=digest(policies[peer_name]))
        paths=[folder/role/f"call_{index:02d}"/"RESULT.json" for role,index in front.FRONT_STAGES]
        has_prefix=all(f.is_file() for f in paths) and all(meters[h]["status"]=="COMPLETE" for h in sequence[:6])
        if not has_prefix:
            for name,mode,owner in CANDIDATES[branch]:
                pred[name]=floor
                details[name]=dict(calls=sequence[:6],status="PREFIX_UNAVAILABLE",policy=digest(policies.get(owner,{})))
            if branch=="schema":
                pred.update({k:floor for k in ALTERNATES})
            continue
        assert len(sequence)>=6
        source=projection.sources(folder,events,raw)
        assert projection.pairs({"errors":source.floor})==floor
        process=read(folder/"full/PROCESS.json")
        peer_reads=projection.ordered_reads(source,policies[peer_name])
        assert process["reads"]==peer_reads and source.edges==process["relations"]
        native_answer_file=folder/"full/call_02/RESULT.json"
        answer=read(native_answer_file) if native_answer_file.exists() else {}
        native_edits=projection.peer_edits(source,peer_reads,answer,labels)
        assert projection.restore_peer(native_edits,floor,events,labels)==pred[peer_name]
        details[peer_name].update(edits=native_edits,reads=native_edits["reads"],feedback=peer["feedback"])
        prefix=sequence[:6]
        budget=front.native.CASE_TOKENS-sum(meters[h]["tokens"]+meters[h]["liability"] for h in prefix)
        projections={}
        for name,mode,owner in CANDIDATES[branch]:
            policy=policies.get(owner,{})
            reads=projection.ordered_reads(source,policy)
            read_list=projection.public_reads(events,reads)
            read_id=digest(read_list)
            if read_id not in projections:
                desc=projection.descriptor(source,reads,tax)
                data={"desc":desc,"intervals":source.intervals}
                context=digest(data)
                contexts[context]=data
                projections[read_id]=context,desc
            context,desc=projections[read_id]
            req,_,observations,_=claims.build(desc,source.intervals,events,tax,mode)
            raw_answer,meter=gate.call(req,budget)
            meters[meter["hash"]]=meter
            answer=claims.public_answer(raw_answer,labels)
            pred[name],actions,filters=record_result(source,desc,tax,mode,answer)
            details[name]=dict(calls=prefix+[meter["hash"]],status=meter["status"],context=context,mode=mode,
                reads=read_list,policy=digest(policy),answer=answer,actions=actions,filters=filters)
            if name=="own":
                fb=projection.read_feedback(source,reads,observations,actions)
                policy_feedback["own"]=fb
                details[name]["feedback"]=fb
            if name=="both":
                for alt,decoder in ALTERNATES.items():
                    raw_alt={**answer,"joint":[]} if alt=="both_joint_off" else answer
                    pred[alt],_,_=claims.decide(desc,source.intervals,events,tax,raw_alt,mode,decoder)
    for name,d in details.items():
        assert len(d["calls"])<=7
        assert sum(meters[h]["tokens"]+meters[h]["liability"] for h in d["calls"])<=front.native.CASE_TOKENS
    record={"case":case,"draw":draw,"predictions":pred,"details":details,"contexts":contexts,"meters":meters,"feedback":policy_feedback}
    save(working/"records"/draw/(case+".json"),record)
    return policy_feedback


def run(release,traces,out,workers,can_send):
    protocol=front.protocol(release)
    adapter=read(release/"ADAPTER.json")
    assert adapter["protocol"]==sha(release/"PROTOCOL.json")
    assert all(sha(HERE/f)==v for f,v in adapter["code"].items())
    assert sha(release/"TAXONOMY.json")==protocol["taxonomy_sha"]
    tax=read(release/"TAXONOMY.json")
    front.lock_run(out,protocol)
    working=out/("analysis_live" if can_send else "analysis_replay")
    unknown=set(protocol["unresolved_hashes"])
    state={d:{name:{} for name in LEARNERS} for d in protocol["draws"]}
    lineage=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(protocol["cases"]),8):
            block=protocol["cases"][start:start+8]
            def apply(job):
                d,row=job
                return one_case(out,working,traces,row,d,state[d],tax,unknown,can_send)
            for d in protocol["draws"]:
                results=list(pool.map(apply,[(d,row) for row in block]))
                for name in LEARNERS:
                    old=state[d][name]
                    evidence=[f for r in results for f in r[name]]
                    new=projection.advance(old,evidence)
                    lineage.append(dict(draw=d,learner=name,through=start+len(block),parent=digest(old),successor=digest(new),
                                        opportunities=len(evidence),credited=sum(int(f["used_novel_source"]) for f in evidence),state=new))
                    state[d][name]=new
            save(working/"LINEAGE.json",lineage)
            print("seven-stage comparisons",start+len(block),"/",len(protocol["cases"]),"each draw",flush=True)
    return working


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,default=HERE.parent)
    parser.add_argument("--traces",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    assert 1<=args.workers<=32
    run(args.release,args.traces,args.out,args.workers,args.live)

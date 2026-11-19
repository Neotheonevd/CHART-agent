"""Verify scores, evidence decisions, budgets and adaptive reading with public source coordinates."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import claims
import front
import pipeline
import projection
from indexed_portable import canonical,digest,read,save,sha


def encode(values):
    data=canonical(values)
    return dict(codec="gzip+base64",sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),
                payload=base64.b64encode(gzip.compress(data,compresslevel=6,mtime=0)).decode("ascii"))


def decode(values):
    assert values["codec"]=="gzip+base64"
    data=gzip.decompress(base64.b64decode(values["payload"],validate=True))
    assert len(data)==values["bytes"] and hashlib.sha256(data).hexdigest()==values["sha256"]
    return json.loads(data)


def pack_agenda(s):
    native=front.native
    positions={e["span_id"]:i for i,e in enumerate(s.events)}
    edges=[[positions[e["from_span"]],positions[e["to_span"]],e["type"]] for e in s.edges]
    relation={e["id"]:i for i,e in enumerate(s.edges)}
    agenda=[]
    for item in native.entries(s.compared,"comparisons")[:16]:
        if not isinstance(item,dict):
            continue
        sid=item.get("candidate_span")
        if not isinstance(sid,str) or sid not in positions:
            continue
        if not all(str(item.get(k,""))[:320] for k in ("error_explanation","alternative_explanation","decisive_observable")):
            continue
        rel=item.get("relation_id")
        queries=[]
        for q in native.entries(item,"queries")[:2]:
            if not isinstance(q,dict):
                continue
            span,mode,needle=q.get("span"),q.get("mode"),q.get("needle")
            if not isinstance(span,str) or span not in positions or mode not in native.MODES or not isinstance(needle,str):
                continue
            n=positions[span]
            start,text,matched=native.read_original(s.events[n],dict(mode=mode,needle=needle[:100]))
            assert s.events[n]["content"][start:start+len(text)]==text
            queries.append([n,mode,start,len(text),matched])
        agenda.append([positions[sid],relation.get(rel) if isinstance(rel,str) else None,queries])
    added=[]
    for handle,(sid,text) in s.lookup.items():
        if handle.startswith("l"):
            n=positions[sid]
            start=s.events[n]["content"].index(text)
            added.append([n,start,start+len(text)])
    return {"edges":edges,"observables":agenda,"local_evidence":added}


def restore_reads(events,plan,policy):
    native=front.native
    lookup={q["id"]:(s["span"],q["text"]) for s in native.catalog_for(events) for q in s["evidence"]}
    for i,(n,a,b) in enumerate(plan["local_evidence"]):
        lookup["l"+str(i)]=events[n]["span_id"],events[n]["content"][a:b]
    edges=[dict(id="e"+str(i),from_span=events[n]["span_id"],to_span=events[m]["span_id"],type=kind)
           for i,(n,m,kind) in enumerate(plan["edges"])]
    bound={}
    comparisons=[]
    for n,rel,options in plan["observables"]:
        item=dict(candidate_span=events[n]["span_id"],error_explanation="present",alternative_explanation="present",
                  decisive_observable="present",queries=[])
        if rel is not None:
            item["relation_id"]=edges[rel]["id"]
        for j,mode,start,length,matched in options:
            key=str(len(bound))
            assert mode in native.MODES and 0<=start<=start+length<=len(events[j]["content"])
            bound[key]=j,start,length,matched
            item["queries"].append(dict(span=events[j]["span_id"],mode=mode,needle=key))
        comparisons.append(item)
    def original(span,q):
        n,a,l,found=bound[q["needle"]]
        assert span["span_id"]==events[n]["span_id"]
        return a,span["content"][a:a+l],found
    reader=front.bind(native.reader,{**native.reader.__globals__,"read_original":original})
    _,reads=reader({"comparisons":comparisons},{e["span_id"]:e for e in events},lookup,policy,relations=edges)
    return reads


def verify(release,traces,labels):
    p=front.protocol(release)
    assert all(sha(release/k)==v for k,v in read(release/"FROZEN.json").items())
    assert sha(release/"PREVIOUS_IDS.json")==p["past_ids_sha"] and sha(release/"TAXONOMY.json")==p["taxonomy_sha"]
    pred=read(release/"PREDICTIONS.json")
    meters=read(release/"RECEIPTS_HASHED.json")
    ledger=read(release/"LINEAGE.json")
    by_block={(r["draw"],r["learner"],r["through"]):r for r in ledger}
    data=decode(read(release/"EVIDENCE_COORDINATES.json"))
    tax=read(release/"TAXONOMY.json")
    previous=set(read(release/"PREVIOUS_IDS.json"))
    previous.add(read(release/"PREVIOUS_ENTRY_CHECK.json")["new_reply"]["id_hash"])
    ids=set(); counts=Counter(); tokens=Counter()
    states={d:{a:{} for a in pipeline.LEARNERS} for d in p["draws"]}
    for start in range(0,len(p["cases"]),8):
        block=p["cases"][start:start+8]
        evidence={d:{a:[] for a in pipeline.LEARNERS} for d in p["draws"]}
        for row in block:
            c=row["case"]
            events=front.events_for(traces,row)
            initial=front.native.catalog_for(events)
            visible=projection.evidence.admitted(events,initial,[],front.native.SIGNAL)
            counts["public_traces"]+=1
            for d in p["draws"]:
                r=data[d][c]; m=meters[d][c]; v=pred[d][c]
                for h,rec in m.items():
                    assert rec["hash"]==h and len(h)==64
                    if rec["status"]=="COMPLETE":
                        assert rec["model"]==p["model"] and rec["liability"]==0
                        assert rec["id_hash"] not in ids and rec["id_hash"] not in previous
                        assert rec["prompt"]+rec["completion"]==rec["tokens"]<=rec["reserve"]
                        ids.add(rec["id_hash"])
                        for key in ("prompt","completion","tokens"):
                            tokens[key]+=rec[key]
                    tokens["unresolved_reserve"]+=rec["liability"]
                assert {h for a in r["details"].values() for h in a["calls"]}==set(m)
                for name,entry in r["details"].items():
                    calls=entry["calls"]
                    assert len(calls)<=7 and sum(m[h]["tokens"]+m[h]["liability"] for h in calls)<=360000
                    if calls:
                        assert calls[0]==row["first_request"]
                    branch="native" if name in ("peer","matched") else "schema"
                    owner={"matched":"peer","both":"schema_peer","anchor":"schema_peer","frozen":None}.get(name,name)
                    state=states[d].get(owner,{})
                    assert digest(state)==entry["policy"]
                    if "reads" not in entry:
                        assert name in ("peer","schema_peer") or v[name]==v["floor"]
                        continue
                    reads=restore_reads(events,r["agendas"][branch],state)
                    assert projection.public_reads(events,reads)==entry["reads"]
                    assert len(reads)<=16
                    counts["reader_choices"]+=1
                    if name in ("peer","schema_peer"):
                        peer=projection.restore_peer(entry["edits"],v["floor"],events,tax["categories"])
                        assert peer==list(map(tuple,v[name]))
                        counts["native_final_decisions"]+=1
                        fb=entry["feedback"]
                        assert len(fb)==len(reads)
                        assert all(q["kind"]+"|"+q["mode"]==f["key"] for q,f in zip(reads,fb,strict=True))
                        # Exact credited handles include reciprocal witnesses from accepted native edits.
                        seen=set(map(tuple,v["floor"])); credit=set()
                        for add,reason,j,node,cat,witness in entry["edits"]["edits"]:
                            if j is None or not add or not reason or cat is None or node!=entry["reads"][j][0]:
                                continue
                            paired=entry["edits"]["required"][j]
                            pair=(events[node]["span_id"],tax["categories"][cat])
                            if pair in seen or len(seen)>=entry["edits"]["capacity"] or paired is not None and paired!=witness:
                                continue
                            seen.add(pair); credit.add(j)
                            if paired is not None:
                                credit.add(paired)
                        expected=[{"key":q["kind"]+"|"+q["mode"],"used_novel_source":i in credit and q["novel"]} for i,q in enumerate(reads)]
                        if not entry["native_error"]:
                            assert fb==expected
                        evidence[d][name].extend(fb)
                        continue
                    cx=r["contexts"][entry["context"]]
                    assert digest(cx)==entry["context"]
                    desc,intervals=cx["desc"],cx["intervals"]
                    req,_,atoms,_=claims.build(desc,intervals,events,tax,entry["mode"])
                    body,reserve=front.TRANSPORT.prepare(req)
                    assert digest(body)==calls[-1] and m[calls[-1]]["reserve"]==reserve
                    found,actions,filters=claims.decide(desc,intervals,events,tax,entry["answer"],entry["mode"])
                    assert found==list(map(tuple,v[name])) and actions==entry["actions"] and filters==entry["filters"]
                    counts["candidate_final_decisions"]+=1
                    for a in actions:
                        for k in [a["at"],*a["supports"]]:
                            atom=atoms[k]
                            assert events[atom["node"]]["content"][atom["start"]:atom["end"]]==atom["text"]
                            counts["adopted_source_coordinates"]+=1
                    if name=="own":
                        from types import SimpleNamespace
                        fb=projection.read_feedback(SimpleNamespace(events=events,visible=visible),reads,atoms,actions)
                        assert fb==entry["feedback"]
                        evidence[d][name].extend(fb)
                    if name=="both":
                        for alt,decoder in pipeline.ALTERNATES.items():
                            answer={**entry["answer"],"joint":[]} if alt=="both_joint_off" else entry["answer"]
                            found,_,_=claims.decide(desc,intervals,events,tax,answer,"both",decoder)
                            assert found==list(map(tuple,v[alt]))
                            counts["same_reply_ablations"]+=1
        for d in p["draws"]:
            for name in pipeline.LEARNERS:
                old=states[d][name]
                new=projection.advance(old,evidence[d][name])
                step=by_block[d,name,start+len(block)]
                assert step["parent"]==digest(old) and step["successor"]==digest(new) and step["state"]==new
                assert step["opportunities"]==len(evidence[d][name]) and step["credited"]==sum(int(x["used_novel_source"]) for x in evidence[d][name])
                states[d][name]=new
                counts["verified_policy_updates"]+=1
    from evaluate import evaluate
    cases,report=evaluate(release,traces,labels)
    assert digest(cases)==digest(read(release/"CASES.json")) and digest(report)==digest(read(release/"SCORES.json"))
    return dict(**counts,unique_new_provider_responses=len(ids),provider_tokens=dict(tokens),score_file=sha(release/"SCORES.json"),
                promotion=report["promotion"]["passed"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,default=HERE.parent)
    parser.add_argument("--traces",type=Path,required=True)
    parser.add_argument("--labels",type=Path,required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=verify(args.release,args.traces,args.labels)
    dest=args.release/"OFFLINE_CHECK.json"
    if args.write and not dest.exists():
        save(dest,result)
    if dest.exists():
        assert read(dest)==result
    print(json.dumps(result),flush=True)

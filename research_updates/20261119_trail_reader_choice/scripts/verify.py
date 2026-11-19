"""Rebuild the published evidence windows, decisions, selection policies and native scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import experiment
import score_choices


def same(left,right):
    return experiment.digest(left)==experiment.digest(right)


def query_receipt(query, result, events, visible, stats):
    native=experiment.front.native
    node=query["node"]
    event=events[node]
    original=event["content"]
    width=query["width"]
    a,b=result["start"],result["end"]
    assert (query["id"],node)==(result["id"],result["node"])
    assert query["length"]==len(original) and query["kind"]==(event["structure"]["kind"] or "unknown")
    assert query["mode"] in native.MODES and 0<=a<=b<=len(original) and b-a==width<=1500
    digest=query["needle_sha"]
    assert len(digest)==64 and bytes.fromhex(digest).hex()==digest
    hit=result["hit"]
    assert result["found"]==(hit is not None)
    if hit is not None:
        u,v=hit
        assert a<=u<v<=b
        assert a==max(0,min(u-min(300,width//4),len(original)-width))
        if query["mode"]=="term":
            literal=hashlib.sha256(original[u:v].encode()).hexdigest()
            stats["case_exact_term_witnesses"]+=int(literal==digest)
            stats["case_folded_term_witnesses"]+=int(literal!=digest)
    if query["mode"]!="term":
        reference=experiment.reader.lookup(events,{**query,"needle_sha":hashlib.sha256(b"").hexdigest()},"",visible)
        assert result==reference
    text=original[a:b]
    usable=len(text.strip())>=6 and (query["mode"]!="term" or hit is not None)
    unseen=sum(not ch.isspace() and all(i<x or i>=y for x,y in visible[event["span_id"]]) for i,ch in enumerate(text,a))
    assert result["usable"]==usable and result["novel"]==(unseen>=12)
    stats["source_windows"]+=1


def check_fit(kit,protocol,events_by_case):
    fit=experiment.read(kit/"FIT.json")
    data=experiment.read(kit/"FIT_EVIDENCE.json")
    assert fit["evidence_digest"]==experiment.digest(data)
    training=protocol["folds"]["design"]
    assert fit["cases"]==training and len(set(training))==16 and not set(training)&set(protocol["folds"]["confirm"])
    observations=[]
    stats=Counter()
    for draw in ("G","H"):
        assert set(data[draw])==set(training)
        for case in training:
            events=events_by_case[case]
            native=experiment.front.native
            visible=experiment.projection.evidence.admitted(events,native.catalog_for(events),[],native.SIGNAL)
            entry=data[draw][case]
            for pair,example in zip(entry["pairs"],entry["observations"],strict=True):
                assert pair["id"]==example["offer"]
                for side,receipt in (("source","left"),("target","right")):
                    query_receipt(pair[side],example[receipt],events,visible,stats)
                keys=experiment.reader.feature_keys(pair)
                usable=example["left"]["usable"] and example["right"]["usable"]
                novel=usable and (example["left"]["novel"] or example["right"]["novel"])
                assert (keys,usable,novel)==(example["keys"],example["usable"],example["novel"])
                observations.append([keys,usable,novel])
    assert len(observations)==fit["examples"] and fit["policy"]==experiment.reader.fit({},observations)
    return fit["policy"],dict(observations=len(observations),**stats)


def expected_offers(agenda,plan,descriptor,events):
    native=experiment.front.native
    edges=agenda["edges"]
    nominated={node for node,_ in descriptor["draft"]+descriptor["leads"]}
    reached={n for n,e in enumerate(events) if e["name"]=="FinalAnswerTool" or
             e["name"]=="CodeAgent.run" and e["structure"]["parent"] is None}
    for _ in range(2):
        reached|={a for a,b,kind in edges if b in reached}
    counter=0
    pairs,singles=[],[]
    for node,rel,options in agenda["observables"]:
        queue=[]
        for n,mode,*_ in options:
            if counter<native.MAX_REQUESTS:
                queue.append((counter,n,mode))
                counter+=1
        if rel is None:
            singles.append(queue)
            continue
        a,b,kind=edges[rel]
        if node not in (a,b) or len(queue)!=2 or {q[1] for q in queue}!={a,b}:
            continue
        positions={q[1]:q for q in queue}
        pairs.append((kind,int(a in nominated)+int(b in nominated),b in reached,positions[a],positions[b]))
    def coords(q):
        return q["id"],q["node"],q["mode"]
    assert len(pairs)==len(plan["pairs"]) and plan["count"]==min(native.MAX_PAIRED_TESTS,len(pairs))
    for i,(record,expected) in enumerate(zip(plan["pairs"],pairs)):
        assert record["id"]==i and (record["relation"],record["nominated"],record["reaches_outcome"],
                                    coords(record["source"]),coords(record["target"]))==expected
    expected=[g[i] for i in (0,1) for g in singles if len(g)>i][:native.READ_SLOTS-2*plan["count"]]
    assert list(map(coords,plan["singles"]))==expected
    for side in ("source","target"):
        width=min([1500]+[len(events[p[side]["node"]]["content"]) for p in plan["pairs"]])
        assert all(p[side]["width"]==width for p in plan["pairs"])
    assert all(q["width"]==min(1500,len(events[q["node"]]["content"])) for q in plan["singles"])


def native_feedback(info,reads,floor,events,categories):
    edits=info["edits"]
    recorded=info["feedback"]
    if info["error"]:
        return recorded
    seen=set(map(tuple,floor))
    credited=set()
    for add,reason,j,node,cat,witness in edits["edits"]:
        if j is None or not add or not reason or cat is None or node!=edits["reads"][j][0]:
            continue
        paired=edits["required"][j]
        pair=(events[node]["span_id"],categories[cat])
        if pair in seen or len(seen)>=edits["capacity"] or paired is not None and paired!=witness:
            continue
        seen.add(pair)
        credited.add(j)
        if paired is not None:
            credited.add(paired)
    expected=[dict(key=r["kind"]+"|"+r["mode"],used_novel_source=i in credited and r["novel"]) for i,r in enumerate(reads)]
    assert expected==recorded
    return expected


def verify_case(events,raw,tax,row,state,fitted,record,pred,meters,stats):
    front,projection,judge,reader=experiment.front,experiment.projection,experiment.judge,experiment.reader
    categories=tax["categories"]
    details=record["details"]
    for name,info in details.items():
        calls=info["calls"]
        assert len(calls)<=7 and sum(meters[h]["tokens"]+meters[h]["liability"] for h in calls)<=360000
        assert not calls or calls[0]==row["first_request"]
        stats["logical_budgets_checked"]+=1
    assert set(meters)=={h for info in details.values() for h in info["calls"]}
    feedback={"peer":[],"schema_peer":[],"online_graph":[]}
    native_reads=[]
    for name in ("peer","schema_peer"):
        info=details[name]
        assert info["policy"]==experiment.digest(state[name])
        if "agenda" not in info:
            assert info["error"]
            feedback[name]=info["feedback"]
            continue
        native_reads=experiment.previous.restore_reads(events,info["agenda"],state[name])
        assert projection.public_reads(events,native_reads)==info["edits"]["reads"]
        assert same(projection.restore_peer(info["edits"],pred["floor"],events,categories),pred[name])
        feedback[name]=native_feedback(info,native_reads,pred["floor"],events,categories)
        stats["original_decisions_checked"]+=1
    shared=record["shared"]
    if not shared:
        assert all(pred[n]==pred["floor"] for n in ("anchor",*experiment.ARMS,*experiment.ABLATIONS))
        assert feedback==record["feedback"]
        return feedback
    base=shared["base"]
    floor=[]
    for (n,cat),(a,b) in zip(base["draft"],base["draft_quotes"],strict=True):
        floor.append(dict(location=events[n]["span_id"],category=categories[cat],evidence=events[n]["content"][a:b]))
    source=SimpleNamespace(events=events,raw=raw,catalogue=front.native.catalog_for(events),floor=floor,
            leads=[dict(location=events[n]["span_id"],category=categories[k]) for n,k in base["leads"]])
    visible=projection.evidence.admitted(events,source.catalogue,[],front.native.SIGNAL)
    assert set((r["location"],r["category"]) for r in floor)<=set(map(tuple,pred["floor"]))
    assert same(projection.descriptor(source,[],tax),base)
    anchor=projection.descriptor(source,native_reads,tax)
    assert same(anchor,shared["anchor"])
    def check_request(req,arm):
        h=details[arm]["calls"][-1]
        body,reserve=front.TRANSPORT.prepare(req)
        assert experiment.digest(body)==h and meters[h]["reserve"]==reserve
        stats["exact_final_requests"]+=1
    prefix=details["schema_peer"]["calls"][:6]
    info=details["anchor"]
    assert info["calls"][:-1]==prefix
    req,_,_,_=experiment.claims.build(anchor,shared["intervals"],events,tax,"anchor")
    check_request(req,"anchor")
    values,actions,_=experiment.claims.decide(anchor,shared["intervals"],events,tax,info["answer"],"anchor")
    assert same(values,pred["anchor"]) and actions==info["actions"]
    plan=shared["plan"]
    expected_offers(details["schema_peer"]["agenda"],plan,base,events)
    offered={q["id"]:q for pair in plan["pairs"] for q in (pair["source"],pair["target"])}
    offered.update({q["id"]:q for q in plan["singles"]})
    paid={int(k):v for k,v in shared["purchased"].items()}
    for k,result in paid.items():
        query_receipt(offered[k],result,events,visible,stats)
    used=set()
    budget=set()
    packets={}
    for name,(method,graph) in experiment.ARMS.items():
        info=details[name]
        assert info["calls"][:-1]==prefix
        selected=reader.ranked(plan,method,state["online_graph"] if name=="online_graph" else fitted)
        assert selected==info["selected"]
        result=reader.execute(plan,selected,lambda q:paid[q["id"]])
        used.update(x["id"] for x in result["reads"])
        assert (result["lookups"],result["source_characters"])==(info["lookups"],info["characters"])
        assert result["lookups"]<=front.native.READ_SLOTS
        budget.add((info["lookups"],info["characters"]))
        desc,tests,ends=judge.augment(base,result,events)
        req,atoms=judge.request(desc,shared["intervals"],events,tax,tests,ends,graph)
        check_request(req,name)
        packet=json.loads(req["messages"][1]["content"])
        if graph:
            assert packet.pop("tested_relations")==tests
        key=tuple(selected)
        assert key not in packets or packets[key]==packet
        packets[key]=packet
        def decide(mode):
            return judge.decide(desc,shared["intervals"],events,tax,info["answer"],tests,ends,atoms,mode)
        values,actions,counts=decide("graph" if graph else "flat")
        assert same(values,pred[name]) and actions==info["changes"] and counts==info["counts"]
        stats["reader_and_judgment_checks"]+=1
        if name=="fitted_graph":
            for ablation in experiment.ABLATIONS:
                alternate=decide("flat" if ablation=="no_local_graph" else ablation)[0]
                assert same(alternate,pred[ablation])
                stats["same_reply_ablations"]+=1
        if name=="online_graph":
            accepted={a["relation_id"] for a in actions}
            feedback[name]=[[reader.feature_keys(plan["pairs"][t["offer"]]),t["usable"],
                            t["novel"] and t["offer"] in accepted] for t in result["tests"]]
    assert used==set(paid) and len(budget)==1
    assert feedback==record["feedback"]
    stats["matched_per_trace_budgets"]+=1
    return feedback


def verify(kit,parent,traces,labels,write=False):
    experiment.load_code(parent)
    protocol,base=experiment.check(kit,parent)
    read,sha,digest=experiment.read,experiment.sha,experiment.digest
    frozen=read(kit/"FROZEN.json")
    assert all(sha(kit/name)==value for name,value in frozen.items())
    spec=read(kit/"CANDIDATE.json")
    assert spec["evidence"]==sha(kit/"FIT_EVIDENCE.json") and spec["checks"]==sha(kit/"DEVELOPMENT_CHECK.json")
    for name,h in read(parent/"FROZEN.json").items():
        assert sha(parent/name)==h
    prev=set(read(kit/"PAST_REPLY_HASHES.json"))
    pred,meters,lineage=(read(kit/(name+".json")) for name in ("PREDICTIONS","RECEIPTS","LINEAGE"))
    detail=experiment.previous.decode(read(kit/"EVIDENCE.json"))
    score_choices.check_matrix(pred,protocol)
    assert len(lineage)==90
    transitions={(s["draw"],s["through"],s["arm"]):s for s in lineage}
    assert len(transitions)==len(lineage)
    tax=read(parent/"TAXONOMY.json")
    refrows={r["case"]:r for r in base["cases"]}
    dev={c:experiment.front.events_for(traces,refrows[c]) for c in protocol["folds"]["design"]}
    fitted,training=check_fit(kit,protocol,dev)
    states={d:{"peer":{},"schema_peer":{},"online_graph":fitted} for d in protocol["draws"]}
    stats,tokens,status=Counter(),Counter(),Counter()
    ids=set()
    for start in range(0,len(base["cases"]),8):
        block=base["cases"][start:start+8]
        signals={d:{n:[] for n in states[d]} for d in states}
        for row in block:
            c=row["case"]
            events=dev.get(c) or experiment.front.events_for(traces,row)
            raw=read(traces/(c+".json"))
            for d in states:
                for h,m in meters[d][c].items():
                    assert m["hash"]==h and len(h)==64 and 0<=m["reserve"]<=300000
                    status[m["status"]]+=1
                    if m["status"]=="COMPLETE":
                        assert m["model"]==protocol["model"] and m["id_hash"] not in ids and m["id_hash"] not in prev
                        assert m["tokens"]==m["prompt"]+m["completion"]<=m["reserve"] and m["liability"]==0
                        ids.add(m["id_hash"])
                        tokens.update({k:m[k] for k in ("tokens","prompt","completion")})
                        stats["invalid_physical_outputs"]+=int(not m["valid"])
                    tokens["unresolved_reserve"]+=m["liability"]
                feedback=verify_case(events,raw,tax,row,states[d],fitted,detail[d][c],pred[d][c],meters[d][c],stats)
                for name,obs in feedback.items():
                    signals[d][name].extend(obs)
        for d,state in states.items():
            for name,old in list(state.items()):
                obs=signals[d][name]
                new=(experiment.reader.fit if name=="online_graph" else experiment.projection.advance)(old,obs)
                step=transitions[d,start+len(block),name]
                assert (step["parent"],step["state"],step["successor"],step["observations"])==(digest(old),new,digest(new),len(obs))
                state[name]=new
                stats["policy_updates"]+=1
    cases,scores=score_choices.measure_study(kit,parent,traces,labels,pred)
    scores["mechanism"]=score_choices.mechanism(pred,detail,meters)
    scores["physical"]=dict(status=dict(status),unique_replies=len(ids),invalid=stats["invalid_physical_outputs"],**tokens,actual_cny=None)
    def match_or_store(name,value):
        path=kit/name
        if write and not path.exists():
            experiment.save(path,value)
        assert same(read(path),value),name
    match_or_store("CASES.json",cases)
    match_or_store("SCORES.json",scores)
    report=dict(cases=len(base["cases"]),draws=list(states),training=training,verification=dict(stats),physical=scores["physical"],
                scores_sha256=sha(kit/"SCORES.json"),predictions_sha256=frozen["PREDICTIONS.json"])
    match_or_store("VERIFY.json",report)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    for name in ("parent","traces","labels"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    print(json.dumps(verify(args.kit,args.parent,args.traces,args.labels,args.write)),flush=True)

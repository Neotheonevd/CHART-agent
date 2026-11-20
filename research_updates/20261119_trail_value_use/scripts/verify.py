"""Rebuild the registered evidence requests, value-use decisions and baseline policy lineage."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import trial
from trial import read,sha,digest,save


def check(kit,parent,reader,traces,write=False):
    p,base,tax,fit=trial.setup(kit,parent,reader)
    from checks import fixtures
    assert fixtures(trial.binding)==read(kit/"PREFLIGHT.json")["fixtures"]
    assert all(sha(kit/n)==h for n,h in read(kit/"FROZEN.json").items())
    vmod=importlib.util.spec_from_file_location("prior_reader_validation",reader/"scripts/verify.py")
    previous=importlib.util.module_from_spec(vmod);vmod.loader.exec_module(previous)
    evidence=trial.previous.previous.decode(read(kit/"EVIDENCE.json")); pred=read(kit/"PREDICTIONS.json")
    receipts=read(kit/"RECEIPTS.json");old=set(read(kit/"PRIOR_RECEIPT_IDS.json"));seen=set()
    traces_by_id={r["case"]:trial.front.events_for(traces,r) for r in base["cases"]}
    stats=Counter();per_draw={};lineage=[]
    for draw in p["draws"]:
        assert set(evidence[draw])==set(pred[draw])==set(p["cases"])==set(receipts[draw])
        states={"peer":{},"schema_peer":{}}
        counts=per_draw[draw]=Counter()
        for start in range(0,len(base["cases"]),8):
            updates={k:[] for k in states}
            group=base["cases"][start:start+8]
            for row in group:
                c=row["case"];events=traces_by_id[c];raw=read(traces/(c+".json"));mm=receipts[draw][c]
                item=evidence[draw][c]; d=item["details"]; shared=item["shared"]; predictions=pred[draw][c]
                assert set(predictions)==trial.NAMES
                assert {h for v in d.values() for h in v["calls"]}==set(mm)
                for h,r in mm.items():
                    assert r["hash"]==h
                    if r["status"]=="COMPLETE":
                        assert r["model"]==p["model"] and r["tokens"]==r["prompt"]+r["completion"]<=r["reserve"]
                        assert r["id_hash"] not in old and r["id_hash"] not in seen
                        seen.add(r["id_hash"])
                        stats["physical_tokens"]+=r["tokens"]
                for v in d.values():
                    assert len(v["calls"])<=7 and sum(mm[h]["liability"]+mm[h]["tokens"] for h in v["calls"])<=360000
                assert d["peer"]["calls"][:5]==d["schema_peer"]["calls"][:5]
                assert d["peer"]["calls"][0]==row["first_request"]
                for name,current in states.items():
                    entry=d[name]
                    assert entry["policy"]==digest(current)
                    if "agenda" in entry:
                        native_reads=trial.previous.previous.restore_reads(events,entry["agenda"],current)
                        assert trial.projection.public_reads(events,native_reads)==entry["edits"]["reads"]
                        pairs=trial.projection.restore_peer(entry["edits"],predictions["floor"],events,tax["categories"])
                        assert digest(pairs)==digest(predictions[name])
                        assert previous.native_feedback(entry,native_reads,predictions["floor"],events,tax["categories"])==entry["feedback"]
                        counts["peer_decisions"]+=1
                    assert entry["feedback"]==item["feedback"][name]
                    updates[name].extend(entry["feedback"])
                if not shared:
                    assert all(predictions[n]==predictions["floor"] for n in (*trial.ARMS,*trial.ABLATIONS))
                    counts["missing_upstream"]+=1;continue
                floor=shared["base"]
                cuts=shared["intervals"]
                assert len(floor["draft"])==len(cuts)
                initial=[dict(location=events[n]["span_id"],category=tax["categories"][cat],evidence=events[n]["content"][a:b])
                         for (n,cat),(a,b) in zip(floor["draft"],floor["draft_quotes"],strict=True)]
                source=SimpleNamespace(events=events,raw=raw,catalogue=trial.front.native.catalog_for(events),floor=initial,
                     leads=[dict(location=events[n]["span_id"],category=tax["categories"][cat]) for n,cat in floor["leads"]])
                assert digest(trial.projection.descriptor(source,[],tax))==digest(floor)
                plan=shared["plan"];previous.expected_offers(d["schema_peer"]["agenda"],plan,floor,events)
                available={q["id"]:q for pair in plan["pairs"] for q in (pair["source"],pair["target"])}
                available.update({q["id"]:q for q in plan["singles"]})
                visible=trial.projection.evidence.admitted(events,source.catalogue,[],trial.front.native.SIGNAL)
                for q,result in shared["purchased"].items():
                    previous.query_receipt(available[int(q)],result,events,visible,stats)
                regions=trial.binding.field_regions(events,raw);detected=set();used=set();contexts={};nodes_by_policy={};test_orders={}
                for arm,(method,mode) in trial.ARMS.items():
                    entry=d[arm]; ids=trial.chooser.ranked(plan,method,fit)
                    assert ids==entry["selected"] and entry["calls"][:-1]==d["schema_peer"]["calls"][:6]
                    if method not in contexts:
                        contexts[method]=trial.context(shared,ids,events)
                    ctx=contexts[method];desc,tests,ends,readout=ctx
                    req,atoms,fields=trial.binding.prepare(desc,cuts,events,tax,tests,ends,regions,mode)
                    body,reserve=trial.front.TRANSPORT.prepare(req)
                    h=entry["calls"][-1]; assert digest(body)==h and mm[h]["reserve"]==reserve
                    payload=json.loads(req["messages"][1]["content"])
                    displayed=digest(payload["nodes"])
                    assert nodes_by_policy.setdefault(method,displayed)==displayed
                    test_orders[arm]=[t["relation_id"] for t in payload["tested_relations"]]
                    assert (readout["lookups"],readout["source_characters"])==(entry["lookups"],entry["characters"])
                    detected.add((entry["lookups"],entry["characters"]));used.update(str(x["id"]) for x in readout["reads"])
                    for n,(pairs,edits,counts2) in trial.decode(arm,ctx,cuts,events,tax,entry["answer"],atoms,fields).items():
                        assert digest(pairs)==digest(predictions[n]),(draw,c,n)
                        assert digest(entry["mechanism"][n])==digest(dict(edits=edits,counts=counts2))
                        counts["decisions"]+=1
                    counts["exact_requests"]+=1
                assert test_orders["canonical"]==test_orders["literal_only"]==test_orders["bound"]
                counts["order_changed"]+=int(test_orders["canonical"]!=test_orders["learned_legacy"])
                assert len(detected)==1 and used==set(shared["purchased"])
                counts["matched_case_budgets"]+=1
            for name,old_state in list(states.items()):
                new=trial.projection.advance(old_state,updates[name])
                lineage.append(dict(draw=draw,through=start+len(group),arm=name,parent=digest(old_state),state=new,
                                    successor=digest(new),observations=len(updates[name])))
                states[name]=new
    assert lineage==read(kit/"LINEAGE.json")
    result=dict(physical_responses=len(seen),by_draw=per_draw,source_checks=stats,lineage=len(lineage),
                frozen_sha256=sha(kit/"FROZEN.json"),prior_policy_sha256=sha(reader/"FIT.json"))
    if write:
        save(kit/"VERIFY.json",result)
    assert digest(read(kit/"VERIFY.json"))==digest(result)
    print("verified from public source",json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit",type=Path,default=HERE.parent)
    for n in ("parent","reader","traces"):
        cli.add_argument("--"+n,required=True,type=Path)
    cli.add_argument("--write",action="store_true")
    check(**vars(cli.parse_args()))

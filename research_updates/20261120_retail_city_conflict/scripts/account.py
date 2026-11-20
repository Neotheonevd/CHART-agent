"""Inspect native rewards, actual post-review actions, source receipts and physical usage."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from city_trial import ARMS,GROUPS,ORIGINAL,OUT,arm,plan,store
from city_evidence import ADDRESS,ITEMS,city_names,profile_cities,same_city
from retail_evidence import digest,observed


def activity(loc):
    messages=store.read(loc/"MESSAGES.json")
    notes=[n["city_review"] for n in store.read(loc/"ACTIONS.json") if "city_review" in n]
    questions=[(m.get("content") or "").strip().casefold() for m in messages if
               m["role"]=="assistant" and "?" in (m.get("content") or "")]
    events=[]
    for n in notes:
        i=n["at"]
        prefix=messages[:i]
        orders,_,_=observed(prefix)
        profiles=profile_cities(prefix)
        for m in n["matches"]:
            oi,order=orders[m["order"]]
            pi,city=profiles[order["user_id"]]
            cust=prefix[m["customer_at"]]
            assert cust["role"]=="user" and m["customer_city"] in city_names(cust["content"])
            assert oi==m["order_at"] and pi==m["profile_at"] and city==m["stored_city"]
            assert order["status"]=="pending" and same_city(city,order["address"]["city"]) and not same_city(city,m["customer_city"])
            writes=[]
            _,_,facts=observed(messages)
            for f in facts:
                if f["call_message"]<i or f["action"] not in (ADDRESS,ITEMS):
                    continue
                result=json.loads(messages[f["receipt_message"]]["content"])
                if result["order_id"]==m["order"]:
                    writes.append(dict(action=f["action"],at=f["call_message"],receipt=f["receipt_message"],
                        destination_matches=bool(same_city(result.get("address",{}).get("city",""),m["customer_city"]))))
            addr=next((v["at"] for v in writes if v["action"]==ADDRESS and v["destination_matches"]),None)
            item=next((v["at"] for v in writes if v["action"]==ITEMS),None)
            events.append(dict(at=i,customer=m["customer_at"],profile=pi,order=oi,order_hash=digest(m["order"]),
                named_city_hash=digest(m["customer_city"]),stored_city_hash=digest(city),proposal=n["original"],
                revision=n["revised"],original_tools=n["original_tools"],revised_tools=n["revised_tools"],
                question=n["question"],writes=writes,destination_before_item=addr is not None and item is not None and addr<item))
    return dict(reviews=len(notes),questions=len(questions),duplicate_questions=len(questions)-len(set(questions)),events=events)


def measure():
    p=plan()
    assert (OUT/"GITHUB_sealed.json").is_file()
    all_cases,totals,ledger={},{},{}
    physical=Counter()
    seen_ids=set()
    for group,ids in p["cases"].items():
        frozen=store.read(OUT/group/"SEALED.json")
        assert frozen==store.read(OUT/group/"REPLAYED.json")
        cases={}
        for case in ids:
            home=OUT/group/"cases"/case
            saved=set()
            if group.startswith("saved"):
                saved={x["slot"] for x in store.read(ORIGINAL/GROUPS[group]/"cases"/case/"peer/CALLS.json")}
            cells={}
            for mode in ARMS:
                loc=home/arm(mode)
                pin=frozen[case+"/"+mode]
                assert store.sha(loc/pin["file"])==pin["sha256"]
                if pin["file"]!="RESULT.json":
                    cells[mode]=dict(unavailable=True,success=False,reviews=0,events=[])
                    continue
                outcome=store.read(loc/"RESULT.json")
                grade=store.read(loc/"GRADE.json")
                assert outcome["success"]==(abs(grade["reward"]-1)<=1e-6)
                assert outcome["grade_sha256"]==store.sha(loc/"GRADE.json")
                cells[mode]=dict(activity(loc),success=outcome["success"],reward=grade["reward"],unavailable=False,
                    messages=outcome["conversation_sha256"],calls=outcome["logical_calls"],tokens=outcome["logical_tokens"],
                    native_grade=outcome["grade_sha256"],termination=outcome["termination"])
            for directory in (home/"bank").iterdir():
                if not directory.is_dir() or not (directory/"DISPATCH.json").is_file():
                    continue
                request=store.read(directory/"DISPATCH.json")
                key=directory.name
                assert key==digest([request["parent"],request["role"],request["request_hash"]])
                record=dict(group=group,case=case,slot=key,role=request["role"],request=request["request_hash"],
                            parent=request["parent"],origin="saved" if key in saved else "fresh")
                dest=directory/"response.json"
                if dest.is_file():
                    raw=store.read(dest)
                    assert raw["model"]=="deepseek-flash" and raw["id"] not in seen_ids
                    seen_ids.add(raw["id"])
                    usage=raw["usage"]
                    assert usage["total_tokens"]==usage["prompt_tokens"]+usage["completion_tokens"]
                    record.update(status="complete",id_hash=digest(raw["id"]),response=store.sha(dest),
                                  prompt=usage["prompt_tokens"],completion=usage["completion_tokens"],tokens=usage["total_tokens"])
                    kind=record["origin"]
                    physical[kind+"_complete"]+=1
                    for k in ("prompt","completion","tokens"):
                        physical[kind+"_"+k]+=record[k]
                else:
                    record["status"]="unknown"
                    physical["unknown"]+=1
                ledger[group+"/"+case+"/"+key]=record
            cases[case]=cells
        def count(mode,which):
            return sum(cases[c][mode]["success"] for c in which)
        group_totals={}
        for m in ARMS:
            cells=[v[m] for v in cases.values()]
            group_totals[m]=dict(scheduled=len(ids),scored=sum(not c["unavailable"] for c in cells),success=count(m,ids),
                excluding_design=count(m,[c for c in ids if c not in p["known_design"]]),
                activated=[c for c in ids if cases[c][m]["reviews"]],
                reviews=sum(c["reviews"] for c in cells),questions=sum(c.get("questions",0) for c in cells),
                duplicate_questions=sum(c.get("duplicate_questions",0) for c in cells),
                logical_calls=sum(c.get("calls",0) for c in cells),logical_tokens=sum(c.get("tokens",0) for c in cells),
                destination_before_item=sum(e["destination_before_item"] for c in cells for e in c["events"]),
                wins_vs_peer=[c for c in ids if cases[c][m]["success"] and not cases[c]["peer"]["success"]],
                losses_vs_peer=[c for c in ids if cases[c]["peer"]["success"] and not cases[c][m]["success"]])
        totals[group],all_cases[group]=group_totals,cases
    improved=all(totals[g]["both_sources"]["excluding_design"]>totals[g][m]["excluding_design"]
                 for g in ("new_validation","new_test") for m in ("peer","neutral"))
    store.save(OUT/"CASES.json",all_cases)
    store.save(OUT/"RECEIPTS.json",ledger)
    store.save(OUT/"RESULTS.json",dict(groups=totals,unique_physical=dict(physical),promote=improved,
        independent_native={g:store.sha(OUT/g/"REPLAYED.json") for g in GROUPS}))
    print(json.dumps(dict(results={g:{m:(a["success"],a["activated"]) for m,a in tab.items()}
                                  for g,tab in totals.items()},physical=dict(physical),promote=improved),indent=2))


if __name__=="__main__":
    measure()

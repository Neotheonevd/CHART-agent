"""Audit native episodes and SDK journals, then export case scores, mechanisms and usage without conversation text."""
from collections import Counter
import hashlib
import sqlite3

from study import ARMS,OUT,ROOT,evidence,plan,store
import verify_retail


def historic():
    prev=ROOT/"runs/tau2_retail_independent40_20261119_02"
    ids={r["response_id_sha256"] for a in ("native","verification") for r in store.read(prev/a/"RECEIPTS_HASHED.json")}
    for path in (ROOT/"runs/tau2_retail_component_ablation_20261119_01").glob("*/CALLS_HASHED.json"):
        ids.update(r["id_sha256"] for r in store.read(path))
    return sorted(ids)


def public_reviews(notes):
    result=[]
    for entry in notes:
        s=entry.get("scope_review")
        if s is None:
            continue
        sources=set()
        roles=[]
        for item in s["source_graph"]:
            refs=[v for k,v in item.items() if k in ("order_message","profile_message","user_message")]
            refs.extend(v["at"] for v in item.get("observations",[]) if v is not None)
            for info in item.get("sources",[]):
                refs.extend(v for k,v in info.items() if k.endswith("_message"))
            sources.update(refs)
            binding=item["orders"]
            roles.append(dict(condition=item["condition"],actions=item["actions"],source_indices=sorted(set(refs)),
                              distinct_orders=len({k for k in binding if k is not None})))
        learned=[dict(id=evidence.digest([r["kind"],r["action"],r["observation"]]),tasks=r["independent_training_tasks"]) for r in s["prior_facts"]]
        result.append(dict(at=s["at"],conditions=s["conditions"],sources=sorted(sources),graph=roles,
                           prior_facts=learned,proposal=s["proposal"],revised=s["revised"],fallback=s["fallback"]))
    return result


def slot_record(directory,call):
    request=store.read(directory/"request.json")
    assert request["role"]==call["role"] and request["parent"]==call["parent"] and request["request_hash"]==call["request"]
    assert store.read(directory/"DISPATCH.json")==dict(role=call["role"],parent=call["parent"],request_hash=call["request"])
    options=request["provider_fields"]
    assert options["model"]=="deepseek/deepseek-flash" and options["api_base"]=="https://api.deepseek.com"
    assert options["extra_body"]=={"thinking":{"type":"disabled"}} and options["num_retries"]==0 and options["max_tokens"]==2048
    resp=store.read(directory/"response.json")
    assert store.sha(directory/"response.json")==call["response"] and hashlib.sha256(resp["id"].encode()).hexdigest()==call["id_sha"]
    usage=resp["usage"]
    assert usage["total_tokens"]==call["tokens"] and usage["prompt_tokens"]==call["prompt"] and usage["completion_tokens"]==call["completion"]
    return dict(**{k:v for k,v in call.items() if k!="slot"},model=resp["model"],fingerprint=resp.get("system_fingerprint"))


def project(folder,task,arm,physical):
    path=folder/arm
    result=store.read(path/"RESULT.json")
    assert result["task"]==task and result["arm"]==arm and not result["incomplete"]
    files={"conversation_sha256":"MESSAGES.json","calls_sha256":"CALLS.json","actions_sha256":"ACTIONS.json","grade_sha256":"GRADE.json"}
    assert all(result[k]==store.sha(path/n) for k,n in files.items())
    messages=store.read(path/"MESSAGES.json")
    calls=store.read(path/"CALLS.json")
    log=store.read(path/"API_LEDGER.json")
    assert not log.get("problem") and len(log["receipts"])==len(calls)==result["logical_calls"]
    for c,r in zip(calls,log["receipts"],strict=True):
        assert r["status"]=="COMPLETE" and (r["request_sha256"],r["role"],r["tokens"])==(c["request"],c["role"],c["tokens"])
        slot=c["slot"]
        if slot not in physical:
            physical[slot]=slot_record(folder/"bank"/slot,c)
        assert all(physical[slot][k]==v for k,v in c.items() if k!="slot")
    notes=store.read(path/"ACTIONS.json")
    reviews=public_reviews(notes)
    parallel=0;writes=[]
    for m in messages:
        if m["role"]!="assistant":
            continue
        actions=m.get("tool_calls") or []
        operations=[[c["name"],c["arguments"]] for c in actions if c["name"] in evidence.WRITES]
        parallel+=int(bool(operations) and len(actions)>1)
        writes.extend(operations)
    grade=store.read(path/"GRADE.json")
    return dict(reward=result["score"],success=result["success"],termination=result["termination"],
                messages=len(messages),slots=[c["slot"] for c in calls],logical_calls=len(calls),logical_tokens=result["logical_tokens"],
                parallel_write_turns=parallel,writes=len(writes),write_sequence_sha256=evidence.digest(writes),
                conversation_sha256=result["conversation_sha256"],official_grade_sha256=result["grade_sha256"],
                actions_sha256=result["actions_sha256"],calls_sha256=result["calls_sha256"],
                database_match=(grade.get("db_check") or {}).get("db_match") if grade else None,
                nl_reward=(grade.get("reward_breakdown") or {}).get("NL_ASSERTION") if grade else None,
                nl_count=len(grade.get("nl_assertions") or []) if grade else None,reviews=reviews,
                peer_events=dict(Counter(k for e in notes for k in e if k!="scope_review")))


def main():
    p=plan()
    cases,physical,verified,manifests={},{},{},{}
    for cohort,ids in p["cohorts"].items():
        study=OUT/cohort
        official=store.read(study/"SEALED.json");reproduced=store.read(study/"REPLAYED.json")
        assert reproduced==official and official["protocol"]==store.sha(OUT/"PROTOCOL.json")
        verified[cohort]=store.sha(study/"REPLAYED.json")
        manifests[cohort]=reproduced
        cases[cohort]={};physical[cohort]={}
        for c in ids:
            folder=study/"cases"/c
            pool={};row={}
            for a in (["stock"] if cohort=="fit" else ARMS):
                assert store.sha(folder/a/"RESULT.json")==official["cases"][c+"/"+a]
                row[a]=project(folder,c,a,pool)
            assert set(pool)=={x.name for x in (folder/"bank").iterdir() if x.is_dir()}
            assert not any((folder/"bank").glob("*/UNKNOWN.json"))
            cases[cohort][c]=row
            physical[cohort][c]=pool
    with sqlite3.connect(OUT/"usage.sqlite") as cx:
        assert cx.execute("select count(*) from uncertain").fetchone()[0]==0
        for cohort,rows in cases.items():
            for a in next(iter(rows.values())):
                n,done,t,predicted=cx.execute("select count(*),sum(complete),sum(tokens),sum(nanos) from calls where scenario=? and arm=?",(cohort,a)).fetchone()
                assert n==done==sum(r[a]["logical_calls"] for r in rows.values()) and t==sum(r[a]["logical_tokens"] for r in rows.values())
                assert n<=p["aggregate"]["calls"] and t<=p["aggregate"]["tokens"] and predicted<=p["aggregate"]["nanos"]
    receipts=dict(older_retail_ids=historic(),physical=physical,actual_cny=None)
    store.save(OUT/"CASES.json",cases)
    store.save(OUT/"RECEIPTS.json",receipts)
    summary=verify_retail.summarize(p,store.read(OUT/"CASES.json"),receipts)
    store.save(OUT/"RESULTS.json",summary)
    store.save(OUT/"NATIVE_REPLAYS.json",manifests)
    names=("PROTOCOL.json","PROTOCOL_FROZEN.json","MEMORY.json","MEMORY_FROZEN.json","CASES.json","RECEIPTS.json","RESULTS.json",
           "PUBLIC_REFERENCE.json","CASE_PATHS.json","NATIVE_REPLAYS.json")
    store.save(OUT/"FROZEN.json",dict(files={n:store.sha(OUT/n) for n in names},native_replays=verified))
    check=verify_retail.verify(OUT)
    store.save(OUT/"OFFLINE_CHECK.json",check)
    for k,v in summary["cohorts"].items():
        print(k,{a:s["successes"] for a,s in v["arms"].items()},v["physical"],flush=True)
    print(check,flush=True)


if __name__=="__main__":
    main()

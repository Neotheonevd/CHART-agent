"""Offline native re-execution, evidence-delivery verification and independent physical usage accounting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import socket
from unittest.mock import patch

import experiment as ex
from experiment import ARMS, CHECK, OUT, STUDIES, native, ordered, policy, prior, prior_grade, seal


def summarize_turn(iv):
    if not iv:
        return None
    proof = {}
    for family, nodes in iv["reasons"].items():
        proof[family] = {k:v for k,v in nodes.items() if k in ("offer","authorization","operations","disruption","request","reservation","checked_through")}
        if "unchecked" in nodes:
            proof[family]["unread_segment_count"] = len(nodes["unchecked"])
    return dict(families=sorted(proof),visible_evidence=proof,step=iv["before"],prefix_sha256=iv["prefix_sha256"],
                prompt_suffix_sha256=iv["instruction_sha256"], proposed_tools=[c["name"] for c in iv["draft"]["tool_calls"]],
                revised_tools=[c["name"] for c in iv["revision"]["tool_calls"]], changed=semantic(iv["draft"])!=semantic(iv["revision"]))


def semantic(message):
    return message["content"],[(c["name"],c["arguments"]) for c in message["tool_calls"]]


def one_task(study,row):
    case = row["task"]
    folder = OUT/study/"cases"/case
    safe, task = prior.task_at(row), next(t for t in prior.get_tasks() if t.id==case)
    historical = set()
    if study=="prior_prefix":
        old = ordered.ORDERED/"cases"/case
        historical = {v["slot"] for v in native.load(old/"native.json")["sequence"]+native.load(old/"native.reward.json")["judge_sequence"]}
    used, arms, receipts, interventions = set(),{},[],{}
    with patch.object(socket.socket,"connect",side_effect=AssertionError("Offline audit attempted a connection")), \
         patch.object(socket.socket,"connect_ex",side_effect=AssertionError("Offline audit attempted a connection")):
        for arm in ARMS:
            record = ex.sealed_case(folder,arm)
            rebuilt = ex.episode(safe,arm,folder,False)
            assert all(rebuilt[k] == record[k] for k in CHECK), (study,case,arm,"native simulation mismatch")
            grade = prior_grade.official_grade(folder,record,task,live=False)
            assert grade == native.load(folder/(arm+".reward.json"))
            official = grade["official"]
            if official:
                db,comm = [official["reward_breakdown"][k] for k in ("DB","COMMUNICATE")]
                assert db == official["db_check"]["db_match"] and db*comm==official["reward"]
            else:
                db,comm = None,None
            seq = record["sequence"]+grade["judge_sequence"]
            used.update(c["slot"] for c in seq)
            iv = record["intervention"]
            review_calls=[]
            for c in record["sequence"]:
                if c["role"] != "agent":
                    continue
                req = native.load(folder/"bank"/c["slot"]/"calls/call_0001_agent/REQUEST.json")
                system = str(req["messages"][0]["content"])
                if "Private pre-dispatch review." in system:
                    assert iv and system.endswith(policy.prompt(iv["reasons"],arm,iv["draft"]))
                    review_calls.append(c["slot"])
            assert len(review_calls) == int(bool(iv))
            interventions[arm] = iv
            arms[arm] = dict(reward=official["reward"] if official else None,db=db,communication=comm,
                scoring_status=grade["status"],termination=record["termination"],steps=record["steps"],roles=dict(Counter(c["role"] for c in seq)),
                calls=len(seq),tokens=sum(c["tokens"] for c in seq), intervention=summarize_turn(iv),review_slots=review_calls,
                conversation_sha256=record["conversation_sha256"],database_sha256=record["database_sha256"],
                used_slots=[c["slot"] for c in seq])
            if not iv:
                assert record["conversation_sha256"] == arms["native"]["conversation_sha256"]
        left,right=interventions["evidence"],interventions["neutral"]
        assert bool(left)==bool(right)
        if left:
            assert all(left[k]==right[k] for k in ("before","draft","prefix_sha256","reasons"))
        disk = {p.name for p in (folder/"bank").iterdir()}
        assert used==disk and historical<=disk, (study,case,used^disk)
        for slot in sorted(used):
            d=folder/"bank"/slot
            ledger=native.load(d/"api.json")
            r,=ledger["receipts"]
            assert r["status"]=="COMPLETE" and not ledger["unknown_reserved_tokens"] and not r.get("dry_run")
            wire = d/r["wire_response_file"]
            provider=native.load(wire)
            assert native.sha(wire)==r["response_sha256"] and provider["usage"]==r["usage"]
            assert provider["id"]==r["response_id"] and provider["model"]==r["response_model"]==prior.MODEL
            receipts.append(dict(study=study,task=case,slot=slot,role=r["audit_role"],request=r["request_hash"],response=r["response_sha256"],
               response_id_sha256=sha256(provider["id"].encode()).hexdigest(),model=provider["model"],status=r["status"],
               usage=r["usage"],source="prior_native" if slot in historical else "new"))
    return dict(task=case,arms=arms),receipts


def summarize(study, rows):
    out = OUT/study
    results, ledger = [],[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(one_task,study,r) for r in rows]
        for job in futures:
            case,physical=job.result()
            results.append(case); ledger.extend(physical)
    assert len(results)==50 and len({r["response_id_sha256"] for r in ledger})==len(ledger)
    groups={}
    for name in ARMS:
        records=[r["arms"][name] for r in results]
        reasons=Counter(k for r in records if r["intervention"] for k in r["intervention"]["families"])
        groups[name]=dict(scheduled=len(records),scored=sum(r["reward"] is not None for r in records),
            successes=sum(r["reward"]==1 for r in records),db=sum(r["db"]==1 for r in records),
            communication=sum(r["communication"]==1 for r in records),triggered=sum(r["intervention"] is not None for r in records),
            reasons=dict(reasons),logical_calls=sum(r["calls"] for r in records),logical_tokens=sum(r["tokens"] for r in records))
    pairs={b:prior_grade.compare(results,"evidence",b) for b in ARMS if b!="evidence"}
    totals={}
    for source in ("new","prior_native"):
        selected=[r for r in ledger if r["source"]==source]
        totals[source]=dict(calls=len(selected),tokens=sum(r["usage"]["total_tokens"] for r in selected),
            role_calls=dict(Counter(r["role"] for r in selected)),
            usage={k:sum(r["usage"].get(k,0) for r in selected) for k in
                   ("prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens")})
    seal(out/"RECEIPTS_HASHED.json",ledger)
    result = dict(study=study,n=len(results),arms=groups,full_vs=pairs,physical=totals,
        protocol=native.sha(OUT/"PROTOCOL.json"),trajectory_seals=native.sha(OUT/"TRAJECTORIES_FROZEN.json"),
        receipts_sha256=native.sha(out/"RECEIPTS_HASHED.json"),per_task=results,actual_cost_cny=None,
        all_scheduled_trajectories_reexecuted=True,all_api_bodies_and_official_grades_checked=True)
    seal(out/"RESULTS.json",result)
    print(study,groups,pairs,totals,flush=True)


if __name__=="__main__":
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument("study",choices=STUDIES)
    study=args.parse_args().study
    plan=ex.verify()
    assert native.load(OUT/"TRAJECTORIES_FROZEN.json")["sha256"]==ex.trajectories(plan)
    summarize(study,plan["tasks"])

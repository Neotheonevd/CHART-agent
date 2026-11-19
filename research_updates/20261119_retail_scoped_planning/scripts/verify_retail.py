"""Check the public Retail evidence, correct denominators, coupled paths, resources, and component comparisons."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def saved_digest(obj):
    data=json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2).encode()
    return hashlib.sha256(data).hexdigest()


def check_reference(root,protocol):
    source=read(root/"PUBLIC_REFERENCE.json")
    trials=source["case_trials"]
    cohorts=protocol["cohorts"]
    groups=dict(base114=set(cohorts["fit"]+cohorts["validation"]+cohorts["test_A"]),
                official_test40=cohorts["test_A"],validation37=cohorts["validation"],fit37=cohorts["fit"])
    assert source["task_object_exact_after_official_parse"] and set(trials)==set(source["task_hashes"])==groups["base114"]
    assert source["source"]["revision"]=="f14b4793c7570a452ab9c479e90b77338f542490"
    for raw in trials.values():
        assert set(raw)=={"0","1","2","3"}
        assert all(r["success"]==(abs(r["reward"]-1)<=1e-6) for r in raw.values())
    for group,ids in groups.items():
        counts=[sum(r["success"] for r in trials[c].values()) for c in ids]
        entry=source["subsets"][group]
        assert entry["tasks"]==len(ids) and entry["strict_across_trials"]==sum(counts)
        for k in range(1,5):
            rate=sum(math.comb(n,k) for n in counts)/(len(ids)*math.comb(4,k))
            assert math.isclose(rate,entry["pass_pow"][str(k)],rel_tol=1e-12)
    return sum(map(len,trials.values()))


def check_paths(root,protocol,cases):
    detail=read(root/"CASE_PATHS.json")
    assert detail["policy_sha256"]==protocol["data"]["policy.md"]
    changed=0
    for group in ("validation","test_A","test_B"):
        observed=detail["changed"][group]
        assert set(observed)=={c for c,row in cases[group].items() if row["full"]["success"]!=row["peer"]["success"]}
        changed+=len(observed)
        for c,arms in observed.items():
            assert set(arms)==set(protocol["arms"])
            for a,trace in arms.items():
                row=cases[group][c][a]
                assert (trace["success"],trace["conversation_sha256"],trace["grade_sha256"])==(row["success"],row["conversation_sha256"],row["official_grade_sha256"])
                assert trace["logical_calls"]==row["logical_calls"] and trace["reviewed_at"]==[e["at"] for e in row["reviews"]]
                for event in trace["accepted_writes"]:
                    assert event["before_message"]<event["receipt_message"] and event["call_message"]<event["receipt_message"]<row["messages"]
        for item in detail["address_receipts_after_item_change"].get(group,[]):
            assert item["action"]=="modify_pending_order_address" and item["before"]=="pending (item modified)"
            assert item["receipt_message"]<cases[group][item["case"]][item["arm"]]["messages"]
    return changed


def paired(rows,left,right):
    wins=[c for c,r in rows.items() if r[left]["success"] and not r[right]["success"]]
    losses=[c for c,r in rows.items() if r[right]["success"] and not r[left]["success"]]
    changed=[c for c,r in rows.items() if r[left]["conversation_sha256"]!=r[right]["conversation_sha256"]]
    paths=[c for c,r in rows.items() if r[left]["write_sequence_sha256"]!=r[right]["write_sequence_sha256"]]
    n=len(rows)
    signs=[int(r[left]["success"])-int(r[right]["success"]) for r in rows.values()]
    rng=random.Random(20261119)
    boots=sorted(sum(rng.choices(signs,k=n))/n for _ in range(4000))
    nonzero=len(wins)+len(losses)
    probability=min(1.,2*sum(math.comb(nonzero,i) for i in range(min(len(wins),len(losses))+1))/2**nonzero)
    return dict(wins=wins,losses=losses,ties=n-nonzero,delta=(len(wins)-len(losses))/n,
                paired_bootstrap_95=[boots[99],boots[3899]],exact_sign_p=probability,changed_dialogues=changed,changed_writes=paths,
                token_delta=sum(r[left]["logical_tokens"]-r[right]["logical_tokens"] for r in rows.values()),
                call_delta=sum(r[left]["logical_calls"]-r[right]["logical_calls"] for r in rows.values()))


def summarize(p,cases,receipts):
    counts=Counter()
    cohorts={}
    for name,rows in cases.items():
        totals=Counter()
        for banks in receipts["physical"][name].values():
            for rec in banks.values():
                for f in ("prompt","completion","tokens"):
                    totals[f]+=rec[f]
                totals["calls"]+=1
        counts.update(totals)
        modes=["stock"] if name=="fit" else p["arms"]
        stats={}
        for a in modes:
            selected=[r[a] for r in rows.values()]
            events=[e for r in selected for e in r["reviews"]]
            conditions=Counter(x for e in events for x in e["conditions"])
            stats[a]=dict(successes=None if name=="fit" else sum(r["success"] for r in selected),n=len(rows),
                database_pass=None if name=="fit" else sum(r["database_match"] is True for r in selected),
                database_evaluated=None if name=="fit" else sum(r["database_match"] is not None for r in selected),
                nl_assertions=None if name=="fit" else sum(r["nl_count"] for r in selected),
                failed_nl=None if name=="fit" else sum(r["nl_reward"]==0 for r in selected),
                logical_tokens=sum(r["logical_tokens"] for r in selected),logical_calls=sum(r["logical_calls"] for r in selected),
                parallel_write_turns=sum(r["parallel_write_turns"] for r in selected),
                tasks_sending_parallel_writes=sum(bool(r["parallel_write_turns"]) for r in selected),
                reviewed_cases=[c for c,r in rows.items() if r[a]["reviews"]],review_events=len(events),conditions=dict(conditions),
                events_with_memory=sum(bool(e["prior_facts"]) for e in events),training_facts_rendered=sum(len(e["prior_facts"]) for e in events),
                fallback=dict(Counter(e["fallback"] for e in events if e["fallback"])))
        comparisons={} if name=="fit" else {a:paired(rows,"full",a) for a in modes if a!="full"}
        cohorts[name]=dict(physical=dict(totals),arms=stats,full_vs=comparisons)
    left,right=cases["test_A"],cases["test_B"]
    repeat={}
    for a in p["arms"]:
        repeat[a]=dict(success_in_both=sum(left[c][a]["success"] and right[c][a]["success"] for c in left),
            success_in_either=sum(left[c][a]["success"] or right[c][a]["success"] for c in left),
            same_writes=sum(left[c][a]["write_sequence_sha256"]==right[c][a]["write_sequence_sha256"] for c in left))
    valid=[cohorts[k]["arms"] for k in ("validation","test_A","test_B")]
    return dict(cohorts=cohorts,repeat=repeat,total_physical=dict(counts),actual_cny=None,
        promotes_success=all(s["full"]["successes"]>s["peer"]["successes"] for s in valid),
        promotes_efficiency=all(s["full"]["successes"]>=s["peer"]["successes"] and s["full"]["logical_tokens"]<s["peer"]["logical_tokens"] for s in valid))


def verify(root):
    p=read(root/"PROTOCOL.json")
    assert sha(root/"PROTOCOL.json")==read(root/"PROTOCOL_FROZEN.json")["sha256"]
    freeze=read(root/"FROZEN.json")
    assert all(sha(root/n)==h for n,h in freeze["files"].items())
    ms=read(root/"MEMORY_FROZEN.json"); memory=read(root/"MEMORY.json")
    assert sha(root/"MEMORY.json")==ms["sha256"] and ms["source_cases"]==p["cohorts"]["fit"]
    fit,valid,test=(set(p["cohorts"][k]) for k in ("fit","validation","test_A"))
    assert (len(fit),len(valid),len(test))==(37,37,40) and not (fit&valid or fit&test or valid&test)
    assert p["cohorts"]["test_A"]==p["cohorts"]["test_B"]
    allowed={}
    cases=read(root/"CASES.json")
    for m in memory:
        distinct={s["case"] for s in m["sources"]}
        assert distinct<=fit and (len(distinct)>=2)==m["eligible"]
        for src in m["sources"]:
            assert 0<=src["before_message"]<src["receipt_message"] and src["call_message"]<src["receipt_message"]<cases["fit"][src["case"]]["stock"]["messages"]
        if m["eligible"]:
            allowed[digest([m["kind"],m["action"],m["fact"]])]=len(distinct)
    receipts=read(root/"RECEIPTS.json")
    manifests=read(root/"NATIVE_REPLAYS.json")
    assert set(manifests)==set(freeze["native_replays"])==set(p["cohorts"])
    past=set(receipts["older_retail_ids"])
    ids=set(); used=Counter(); native_cases=0; seen_tokens=0
    for group,planned in p["cohorts"].items():
        assert set(cases[group])==set(planned)==set(receipts["physical"][group])
        expected_arms={"stock"} if group=="fit" else set(p["arms"])
        manifest=manifests[group]
        assert saved_digest(manifest)==freeze["native_replays"][group] and manifest["protocol"]==sha(root/"PROTOCOL.json")
        assert set(manifest["cases"])=={f"{c}/{a}" for c in planned for a in expected_arms}
        for c,row in cases[group].items():
            assert set(row)==expected_arms
            bank=receipts["physical"][group][c]
            for h,r in bank.items():
                assert h==digest([r["parent"],r["role"],r["request"]]) and r["id_sha"] not in ids|past
                assert r["model"]=="deepseek-flash" and r["tokens"]==r["prompt"]+r["completion"] and r["tokens"]>0
                ids.add(r["id_sha"]); seen_tokens+=r["tokens"]
            touched=set()
            for a,record in row.items():
                native_cases+=1
                original=dict(task=c,arm=a,termination=record["termination"],incomplete=False,score=record["reward"],
                              grade_sha256=record["official_grade_sha256"],**{k:record[k] for k in (
                                  "conversation_sha256","calls_sha256","actions_sha256","success","logical_calls","logical_tokens")})
                assert saved_digest(original)==manifest["cases"][c+"/"+a]
                roles=Counter(); tokens=Counter(); last="root"
                for slot in record["slots"]:
                    touched.add(slot)
                    r=bank[slot]
                    assert r["parent"]==last
                    last=digest([slot,r["response"]])
                    roles[r["role"]]+=1; tokens[r["role"]]+=r["tokens"]
                assert all(v<=p["max_calls_per_role"] for v in roles.values()) and all(v<=p["max_tokens_per_role"] for v in tokens.values())
                assert sum(roles.values())==record["logical_calls"] and sum(tokens.values())==record["logical_tokens"]
                if group=="fit":
                    assert record["success"] is None and not roles["judge"] and record["conversation_sha256"]==ms["traces"][c]
                else:
                    assert isinstance(record["success"],bool) and record["success"]==(abs(record["reward"]-1)<=1e-6)
                for event in record["reviews"]:
                    assert 0<=event["at"]<record["messages"]
                    for ref in event["prior_facts"]:
                        assert ref["tasks"]==allowed[ref["id"]] and a not in ("neutral","no_memory","peer","stock")
                    assert all(0<=n<event["at"] for n in event["sources"])
                used[group,a]+=record["logical_calls"]
            assert touched==set(bank)
    assert all(n<=p["aggregate"]["calls"] for n in used.values())
    readings=summarize(p,cases,receipts)
    assert readings==read(root/"RESULTS.json")
    assert readings["total_physical"]["tokens"]==seen_tokens and readings["total_physical"]["calls"]==len(ids)
    assert sorted(freeze["native_replays"])==sorted(p["cohorts"])
    for group in cases:
        for entry in readings["cohorts"][group]["arms"].values():
            assert entry["logical_tokens"]<=p["aggregate"]["tokens"]
    return dict(verified=True,native_episodes=native_cases,physical_calls=len(ids),known_tokens=seen_tokens,previous_ids_checked=len(past),
                eligible_training_facts=len(allowed),held_out_training_tasks=len(valid),official_test_tasks=len(test),test_draws=2,
                public_reference_trials=check_reference(root,p),discordant_cases_traced=check_paths(root,p,cases),
                promotes_success=readings["promotes_success"],promotes_efficiency=readings["promotes_efficiency"],scores_sha256=sha(root/"RESULTS.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent.parent)
    print(json.dumps(verify(parser.parse_args().directory)),flush=True)

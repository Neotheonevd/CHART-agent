"""Recompute the archived Retail task pairs and match the exact official source/data inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

PEER_COMMIT="bdffd3ccfeabd8c48f3844e0476269a8298c4bb4"
TAG_COMMIT="fc0055dc4e0a316c3f83133267fbd6faaa770992"
MATCH_COMMIT="937fe68bbcc41b81dd1471dea385224ae0662148"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def hashes(base,expected):
    return {k:dict(sha256=sha(base/k) if (base/k).is_file() else None,match=(base/k).is_file() and sha(base/k)==v)
            for k,v in expected.items()}


def audit(peer,official,tag,old,output):
    docs=peer/"records"
    plan=read(docs/"PROTOCOL.json")
    pinned=read(docs/"INPUT_SHA256.json")
    assert all(v["match"] for v in hashes(peer,pinned["source"]).values())
    official_files=hashes(official,pinned["tau2_root"])
    assert all(v["match"] for v in official_files.values()),"Choose the exact matched official checkout"
    domain=official/"data/tau2/domains/retail"
    splits=read(domain/"split_tasks.json")
    population=[t["id"] for t in read(domain/"tasks.json")]
    assert splits["test"]==plan["sample"] and set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["train"]+splits["test"])==set(splits["base"])==set(population)
    rows={}
    for arm,name in (("native","BASELINE_RESULTS.json"),("repair","RESULTS.json")):
        doc=read(docs/name)
        assert doc["seed"]==plan["paired_seed"] and not doc["stopped"]
        assert [r["task_id"] for r in doc["rows"]]==splits["test"]
        for i,r in enumerate(doc["rows"]):
            assert r["index"]==i and r["scored"] and r["success"]==(r["reward"]==1)
            assert r["unknown"]==r["reserved"]==0
            rows.setdefault(r["task_id"],{"task":r["task_id"]})[arm]={k:r[k] for k in ("reward","success","calls","tokens","termination")}
    counts={arm:dict(successes=sum(r[arm]["success"] for r in rows.values()),calls=sum(r[arm]["calls"] for r in rows.values()),
                     tokens=sum(r[arm]["tokens"] for r in rows.values())) for arm in ("native","repair")}
    outcomes={k:[] for k in ("improved","regressed","both_correct","both_failed")}
    for task,r in rows.items():
        a,b=r["native"]["success"],r["repair"]["success"]
        outcomes[("both_correct" if a else "both_failed") if a==b else ("improved" if b else "regressed")].append(task)
    batch=read(docs/"BATCH_USAGE.json")
    assert batch["calls"]==counts["repair"]["calls"] and batch["tokens_or_reserved"]==counts["repair"]["tokens"]
    clips=read(docs/"MECHANISM_AUDIT.json")
    assert set(clips)<=set(rows)
    sources={k:[next(iter(v.values()))["condition"] for v in steps] for k,steps in clips.items()}
    result=dict(scope="Archive row recomputation and exact upstream source matching; zero new provider calls.",
        peer=PEER_COMMIT,official= MATCH_COMMIT,official_tag=TAG_COMMIT,source_files_matched=len(pinned["source"]),
        official_pins=pinned["tau2_root"],matched_tree=official_files,tag_tree=hashes(tag,pinned["tau2_root"]),
        older_airline_tree=hashes(old,pinned["tau2_root"]) if old else None,model=plan["model"],seed=plan["paired_seed"],
        test_seen_during_development=True,split_sizes={k:len(v) for k,v in splits.items()},same_order=True,
        outcomes=outcomes,counts=counts,per_task=list(rows.values()),recorded_interventions=sources,
        role_cap=plan["calls_per_role_per_case"],role_token_cap=plan["tokens_per_role_per_case"],max_steps=plan["max_steps"],
        restored_provider_receipts_from_archived_run=0,actual_cost_cny=None)
    output.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2).encode()
    if output.exists(): assert output.read_bytes()==data
    else: output.write_bytes(data)
    print(counts,"paired",outcomes["improved"],outcomes["regressed"],"official pins",len(official_files),
          "tag matches",sum(v["match"] for v in result["tag_tree"].values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("peer","official","tag","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--old",type=Path)
    a=parser.parse_args()
    audit(a.peer,a.official,a.tag,a.old,a.out)

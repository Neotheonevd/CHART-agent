"""Prepare an add-only, source-free archive of two comparison runs and the cost-matching tools."""
import argparse
import json
from pathlib import Path
import re

import package_who_browser_evidence_20261118 as old

PROJECT=old.PROJECT
PRIOR=old.STAGE
STAGE=PROJECT/"reports/github_updates/who_source_binding_20261118"
PARENT="133f8efc8f7a1808d5fb2159e9d69139dda3a1c3"
REPORT="reports/WhoWhen_数据来源与责任坐标复核_20261118.txt"
NOTE="reports/NEXT_WHO_SOURCE_BINDING_20261118.json"
RUNS=("who_result_origins184_20261118_01","who_coordinate_binding184_20261118_01","who_binding_fallback184_20261118_01")
sha,load,leaves=old.sha,old.load,old.prior.leaves


def save(name,value):
    (STAGE/name).write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))


def prepare():
    receipt=load(PRIOR/"UPLOAD_VERIFIED.json")
    tree=load(PRIOR/"REMOTE_TREE.json")
    assert receipt["passed"] and receipt["commit"]==PARENT and receipt["tree"]==tree["sha"]
    inherited=leaves(tree)
    note=load(PROJECT/NOTE)
    paths={Path(__file__).resolve(),PROJECT/REPORT,PROJECT/NOTE}
    for run in RUNS:
        folder=PROJECT/"runs"/run
        protocol,done,audit,scores=(load(folder/n) for n in ("PROTOCOL.json","DONE.json","AUDIT.json","SCORES.json"))
        assert done["passed"] and audit["passed"] and scores["passed"] and audit["exact_parent_ledgers"]==len(scores["per_case"])==184
        assert done["score_sha256"]==sha(folder/"SCORES.json") and done["audit_sha256"]==scores["audit_sha256"]==sha(folder/"AUDIT.json")
        assert scores["predictions_sha256"]==audit["predictions_sha256"]==sha(folder/"PREDICTIONS.json")
        assert sha(folder/"PROTOCOL.json")==load(folder/"PROTOCOL_FROZEN.json")["sha256"]==audit["protocol_sha256"]
        assert all(sha(folder/n)==h for n,h in load(folder/"PREDICTIONS_FROZEN.json").items())
        assert note["studies"][run]["joint"]=={a:v["joint"] for a,v in scores["summary"]["all"]["arms"].items()}
        assert audit["physical_new_calls"]==0
        if run==RUNS[0]:
            assert audit["independent_entries"]==184 and audit["interventions_sha256"]==sha(folder/"INTERVENTIONS.json")
            paths.add(folder/"INTERVENTIONS.json")
        elif run==RUNS[1]:
            assert audit["independent_entries"]=={"full":184,"local_only":184}
            single=load(folder/"DEPLOYED_step_owner.json")
            assert single["passed"] and single["exact_source_decisions_and_ledgers"]==184
            assert single["score_sha256"]==done["score_sha256"] and single["verification_script_sha256"]==sha(PROJECT/"scripts/who_coordinate_binding_20261118/verify_entry.py")
            paths.update((folder/"DEPLOYED_step_owner.json",PROJECT/"scripts/who_coordinate_binding_20261118/verify_entry.py"))
        else:
            assert audit["verified_three_per_case"]==184 and note["retained"]["resource"]==audit["resources"]["early_repair"]
            assert all(note["retained"][k]==scores["summary"]["all"]["arms"]["early_repair"][k] for k in ("actor","step","joint"))
        for n,h in protocol["code"].items():
            assert sha(PROJECT/n)==h
            paths.add(PROJECT/n)
        paths.update(folder/n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PREDICTIONS.json","PREDICTIONS_FROZEN.json",
                                        "AUDIT.json","SCORES.json","DONE.json"))
        paths.update(folder.glob("OFFICIAL_*.txt"))
    paths.update((PROJECT/"scripts/who_account_reconciliation_20261118").glob("*.py"))
    cost=load(PROJECT/"reports/WHO32_RECEIPT_MATCHABILITY_20261118.json")
    assert note["billing_matchability"]=={k:cost[k] for k in note["billing_matchability"]}
    for rel in note.get("verification_files",[]):
        paths.add(PROJECT/rel)
    entries,expected=[],{}
    for f in sorted(paths):
        raw=f.read_bytes()
        s=raw.decode("utf-8")
        if f.suffix==".json":
            old.prior.previous.check(json.loads(s))
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}",s)
        name=old.PREFIX+f.relative_to(PROJECT).as_posix()
        key=old.git_blob(raw)
        if name in inherited:
            assert inherited[name]==("100644","blob",key),name
            continue
        entries.append(dict(path=name,mode="100644",type="blob",content=s))
        expected[name]=key
    STAGE.mkdir(parents=True,exist_ok=True)
    save("TREE_INPUT.json",dict(base_tree=tree["sha"],tree=entries))
    save("EXPECTED.json",dict(parent=PARENT,base_tree=tree["sha"],files=expected))
    root=f"{old.REPO}/blob/{old.BRANCH}/{old.PREFIX}"
    intro=note["summary"]+"\n\n"+f"[中文报告]({root}{REPORT}) · [逐例对照]({root}runs/{RUNS[-1]}/SCORES.json)"
    (STAGE/"PR_BODY.txt").write_bytes((intro+"\n\n"+load(PRIOR/"PR.json")["body"].strip()+"\n").encode("utf-8"))
    print(json.dumps(dict(new_files=len(entries),prior_files=len(inherited))))


def tree_proof():
    e=load(STAGE/"EXPECTED.json")
    prior=load(PRIOR/"REMOTE_TREE.json")
    tree=load(STAGE/"REMOTE_TREE.json")
    assert e["parent"]==PARENT and prior["sha"]==e["base_tree"]
    assert tree["sha"]==load(STAGE/"TREE_RECEIPT.json")["sha"]
    before=leaves(prior)
    added={k:("100644","blob",h) for k,h in e["files"].items()}
    assert set(before).isdisjoint(added) and leaves(tree)==before|added
    return tree["sha"],len(before),len(added)


def commit_input():
    tree,_,_=tree_proof()
    save("COMMIT_INPUT.json",dict(tree=tree,parents=[PARENT],message="Trace consumed data and recover source-bound Who&When predictions"))


def ref_input():
    tree,_,_=tree_proof()
    c=load(STAGE/"COMMIT.json")
    assert c["tree"]["sha"]==tree and [p["sha"] for p in c["parents"]]==[PARENT]
    save("REF_INPUT.json",dict(sha=c["sha"],force=False))


def verify():
    tree,before,added=tree_proof()
    c,pr=load(STAGE/"COMMIT.json"),load(STAGE/"PR.json")
    assert c["tree"]["sha"]==tree and [p["sha"] for p in c["parents"]]==[PARENT]
    assert pr["headRefOid"]==c["sha"] and pr["headRefName"]==old.BRANCH and pr["baseRefName"]=="main"
    assert pr["isDraft"] and pr["state"]=="OPEN" and pr["url"]==old.REPO+"/pull/1"
    assert pr["body"].replace("\r\n","\n").strip()==(STAGE/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    record=dict(passed=True,commit=c["sha"],parent=PARENT,tree=tree,pr=pr["url"],new_files=added,inherited_unchanged=before)
    save("UPLOAD_VERIFIED.json",record)
    print(json.dumps(record))


if __name__=="__main__":
    actions=dict(prepare=prepare,commit_input=commit_input,ref_input=ref_input,verify=verify)
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=actions)
    actions[cli.parse_args().phase]()

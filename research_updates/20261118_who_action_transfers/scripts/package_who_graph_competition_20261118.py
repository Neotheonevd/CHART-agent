"""Publish only sealed, deidentified graph comparisons alongside the existing research PR."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PROJECT=Path(__file__).resolve().parents[1]
PREV=PROJECT/"reports/github_updates/who_independent_nomination_20261118"
STAGE=PROJECT/"reports/github_updates/who_graph_competition_20261118"
PARENT="19fd3ef9a9ca75b49dc74714e14915e51c2f242d"
BRANCH="codex/trail-raw148-research-20261116"
REPO="https://github.com/Neotheonevd/corex-rsi"
PREFIX="research_updates/20261118_who_graph_competition/"
REPORT="reports/WhoWhen_解释图裁决与规划对照_20261118.txt"
NEXT="reports/NEXT_WHO_GRAPH_COMPETITION_20261118.json"
FOLDERS=("graph_competition","graph_policy","graph_deployment")


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name,value):
    (STAGE/name).write_bytes((json.dumps(value,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))


def check(v):
    if isinstance(v,list):
        for x in v:
            check(x)
    if isinstance(v,dict):
        forbidden={"messages","history","api_key","wire_response_file","consumer_quote","producer_quote",
                   "mistake_reason","mistake_step","mistake_agent","authorization","prompt","completion"}
        assert not forbidden.intersection(v),forbidden.intersection(v)
        for x in v.values():
            check(x)


def prepare():
    old=load(PREV/"COMMIT.json")
    tree=load(PREV/"REMOTE_TREE.json")
    previous=load(PREV/"UPLOAD_VERIFIED.json")
    assert previous["passed"] and old["sha"]==previous["commit"]==PARENT
    assert tree["sha"]==old["tree"]["sha"] and not tree["truncated"] and not any(v["path"].startswith(PREFIX) for v in tree["tree"])
    paths=[PROJECT/REPORT,PROJECT/NEXT,Path(__file__).resolve()]
    for module in ("responsibility_graph","paired_responsibility_read","graph_strategy"):
        paths.append(PROJECT/"worktrees/followup_20261111/v28_upgrade/draft_rsi"/(module+".py"))
    for test in ("test_responsibility_graph.py","test_graph_strategy.py"):
        paths.append(PROJECT/"worktrees/followup_20261111/v28_upgrade/tests"/test)
    add={"graph_competition":("GRAPH_PLANS.json","INDEPENDENT_PLANS.json","PLANS_FROZEN.json","LOCAL_RECEIPT_SCAN.json","REQUEST_HASHES.txt","PAIR_ORDER_AUDIT.json"),
         "graph_policy":("TRAINED_POLICY.json",),"graph_deployment":("ROUTES.json","ROUTES_FROZEN.json")}
    scores=[]
    for name in FOLDERS:
        paths.extend(sorted((PROJECT/"scripts"/f"who_{name}_20261118").glob("*.py")))
        d=PROJECT/f"runs/who_{name}184_20261118_01"
        done=load(d/"DONE.json")
        audit=load(d/"OFFLINE_AUDIT.json")
        score=load(d/"SCORES.json")
        scores.append(score["summary"]["all"])
        assert done["passed"] and audit["passed"] and score["passed"] and audit["n"]==len(score["per_case"])==184
        assert done["score_sha256"]==sha(d/"SCORES.json") and done["audit_sha256"]==score["audit_sha256"]==sha(d/"OFFLINE_AUDIT.json")
        assert score["predictions_sha256"]==sha(d/"PREDICTIONS.json")
        paths.extend(d/n for n in ("PROTOCOL.json","PROTOCOL_FROZEN.json","PUBLIC_COHORT.json","PREDICTIONS.json",
                     "PREDICTIONS_FROZEN.json","OFFLINE_AUDIT.json","SCORES.json","DONE.json",*add[name]))
        if name=="graph_policy":
            training=list((d/"training").glob("*/BEFORE_FEEDBACK.json"))
            assert len(training)==48
            paths.extend(training)
    summary=load(PROJECT/NEXT)
    assert summary["graph_joint"]==scores[0]["arms"]["full"]["joint"]
    assert summary["policy_joint"]==scores[1]["arms"]["full"]["joint"]
    assert summary["deployment_joint"]=={a:m["joint"] for a,m in scores[2]["arms"].items()}
    single=PROJECT/summary["retained_candidate"]["run"]
    proof=load(single/"AUDIT.json")
    assert proof["passed"] and proof["exact_per_case_ledgers"]==184 and proof["decisions_sha256"]==sha(single/"DECISIONS.json")
    assert proof["n_joint"]==summary["retained_candidate"]["joint"] and proof["post_seed_calls_on_retained"]==0
    diag=load(single/"FAILURE_COVERAGE.json")
    assert diag["passed"] and diag["summary"]["misses"]==184-proof["n_joint"]
    paths.extend(sorted((PROJECT/"scripts/who_selective_terminal_20261118").glob("*.py")))
    paths.extend(single/n for n in ("PROTOCOL.json","DECISIONS.json","DECISIONS_FROZEN.json","AUDIT.json","FAILURE_COVERAGE.json"))
    assert len(paths)==len(set(paths))
    files={}
    entries=[]
    for p in sorted(paths):
        content=p.read_bytes()
        text=content.decode("utf-8")
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}",text),p.name
        if p.suffix==".json":
            check(json.loads(text.lstrip("\ufeff")))
        remote=PREFIX+p.relative_to(PROJECT).as_posix()
        files[remote]=hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest()
        entries.append(dict(path=remote,mode="100644",type="blob",content=text))
    STAGE.mkdir(parents=True,exist_ok=True)
    base=REPO+"/blob/"+BRANCH+"/"+PREFIX
    intro=summary["pr_summary"]+"\n\n"+f"[中文报告]({base}{REPORT}) · [逐例部署对照]({base}runs/who_graph_deployment184_20261118_01/SCORES.json) · [图裁决消融]({base}runs/who_graph_competition184_20261118_01/SCORES.json)\n\n"
    (STAGE/"PR_BODY.txt").write_bytes((intro+load(PREV/"PR.json")["body"].strip()+"\n").encode("utf-8"))
    save("EXPECTED.json",dict(parent=PARENT,base_tree=tree["sha"],files=files))
    save("TREE_INPUT.json",dict(base_tree=tree["sha"],tree=entries))
    save("PARENT_TREE.json",tree)
    print(json.dumps(dict(added=len(entries),parent=PARENT,raw_and_credential_scan=True)))


def verify():
    expected=load(STAGE/"EXPECTED.json")
    parent=load(STAGE/"PARENT_TREE.json")
    tree=load(STAGE/"REMOTE_TREE.json")
    pr=load(STAGE/"PR.json")
    commit=load(STAGE/"COMMIT.json")
    assert not parent["truncated"] and not tree["truncated"] and expected["base_tree"]==parent["sha"]
    assert [v["sha"] for v in commit["parents"]]==[PARENT] and commit["tree"]["sha"]==tree["sha"]
    assert pr["headRefOid"]==commit["sha"] and pr["headRefName"]==BRANCH and pr["baseRefName"]=="main"
    assert pr["url"]==REPO+"/pull/1" and pr["isDraft"] and pr["state"]=="OPEN"
    assert pr["body"].strip().replace("\r\n","\n")== (STAGE/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    def leaves(t):
        return {v["path"]:(v["mode"],v["type"],v["sha"]) for v in t["tree"] if v["type"]!="tree"}
    old=leaves(parent)
    new={k:("100644","blob",v) for k,v in expected["files"].items()}
    assert set(old).isdisjoint(new) and leaves(tree)==old|new
    proof=dict(passed=True,parent=PARENT,commit=commit["sha"],tree=tree["sha"],pr=pr["url"],
               new_files=len(new),inherited_leaves_unchanged=len(old))
    save("UPLOAD_VERIFIED.json",proof)
    print(json.dumps(proof))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","verify"))
    (prepare if ap.parse_args().phase=="prepare" else verify)()

"""Prepare a narrow private research update and compare its entire remote tree to its parent."""
import argparse
import hashlib
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
STAGE=PROJECT/"reports/github_updates/who_outcome_review_20261118"
PARENT_SHA="c5481bb71f1309584bd2b4cddb387c9aecb50b38"
BRANCH="codex/trail-raw148-research-20261116"
PREFIX="research_updates/20261118_who_outcome_review/"
REPO="https://github.com/Neotheonevd/corex-rsi"
REPORT="reports/WhoWhen_终局证据与规划消融_20261118.txt"
NEXT="reports/NEXT_WHO_OUTCOME_RESEARCH_20261118.json"
FOLDERS=("who_outcome_review184_20261118_01","who_multistage_review184_20261118_01","who_unrestricted_review184_20261118_01")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, value):
    (STAGE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(text):
    data=text.encode("utf-8")
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def prepare():
    parent=load(STAGE/"PARENT_COMMIT.json")
    parent_tree=load(STAGE/"PARENT_TREE.json")
    assert parent["sha"]==PARENT_SHA and not parent_tree["truncated"] and parent_tree["sha"]==parent["tree"]["sha"]
    assert not any(p["path"].startswith(PREFIX) for p in parent_tree["tree"])
    runs=[PROJECT/"runs"/n for n in FOLDERS]
    a,b,c=runs
    for d in (a,b):
        assert load(d/"DONE.json")["scores_sha256"]==sha(d/"SCORES.json")
        assert load(d/"DONE.json")["audit_sha256"]==sha(d/"OFFLINE_AUDIT.json")
    assert load(c/"DONE.json")["bounds_sha256"]==sha(c/"BOUNDS.json")
    assert load(c/"DONE.json")["paths_sha256"]==sha(c/"PATHS.json")
    scores=load(a/"SCORES.json")["summary"]["all"]["arms"]
    assert [scores[x]["joint"] for x in ("terminal_routed","without_terminal","without_local_review","facts_only")]==[73,70,71,72]
    for phase,targets in [("all",[73,73,73,71]),("evaluation",[57,57,57,55])]:
        groups=load(b/"SCORES.json")["summary"][phase]["arms"]
        assert [groups[arm]["joint"] for arm in ("full","no_outcome_review","no_planner_learning","neither")]==targets
    assert load(c/"BOUNDS.json")["all"]["fixed_candidate_joint_bounds"]==[59,79]
    assert load(c/"LOCAL_RECEIPT_SCAN.json")["api_journals"]==17752
    paths=[PROJECT/REPORT,PROJECT/NEXT,Path(__file__)]
    paths += [PROJECT/"worktrees/followup_20261111/v28_upgrade"/p for p in
              ("draft_rsi/outcome_review.py","tests/test_outcome_review.py")]
    for name in ("who_outcome_review_20261118","who_multistage_review_20261118","who_unrestricted_review_20261118"):
        paths.extend((PROJECT/"scripts"/name).glob("*.py"))
    artifacts=(
        ("PROTOCOL","PROTOCOL_FROZEN","PUBLIC_COHORT","PLANS","PLANS_FROZEN","PREDICTIONS","PREDICTIONS_FROZEN","OFFLINE_AUDIT","SCORES","DONE"),
        ("PROTOCOL","PROTOCOL_FROZEN","PUBLIC_COHORT","TRAINED_POLICY","PREDICTIONS","PREDICTIONS_FROZEN","OFFLINE_AUDIT","SCORES","DONE"),
        ("PROTOCOL","PROTOCOL_FROZEN","LOCAL_RECEIPT_SCAN","PATHS","PATHS_FROZEN","BOUNDS","DONE"),
    )
    for folder,names in zip(runs,artifacts,strict=True):
        paths.extend(folder/(n+".json") for n in names)
    paths.extend((b/"choices").glob("*/BEFORE.json"))
    paths.append(c/"REQUEST_HASHES.txt")
    assert len(list((b/"choices").glob("*/BEFORE.json")))==184
    mapping={PREFIX+f.relative_to(PROJECT).as_posix():f.read_text(encoding="utf-8-sig") for f in paths}
    assert len(mapping)==len(paths) and all("missing_unrestricted_requests/" not in k for k in mapping)
    # Only public IDs, validated decisions and receipts without prompts are shipped.
    def check_keys(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                assert k not in ("messages","history","api_key","wire_response_file","consumer_quote","producer_quote"),k
                check_keys(v)
        if isinstance(obj,list):
            for item in obj:
                check_keys(item)
    for k,content in mapping.items():
        if k.endswith(".json"):
            check_keys(json.loads(content))
    private=(PROJECT/".env").read_text(encoding="utf-8-sig")
    key=next(x.partition("=")[2].strip().strip("\"'") for x in private.splitlines() if x.startswith("DEEPSEEK_API_KEY="))
    assert key and all(key not in v for v in mapping.values())
    base=REPO+"/blob/"+BRANCH+"/"
    body=(
        "Who&When 的终局证据调度在 184 条公开轨迹上联合正确 73 条，与原规划学习方法持平，少用 405,509 个逻辑 token。"
        "移除终局条件降到 70，在相同触发点移除局部比较降到 71。六组均使用 707 次逻辑调用。\n\n"
        "规划学习与终局裁决的四组结果为 73、73、73、71。扩充提议输入后也启用终局裁决的变体已经核验 156 条，其中 59 条联合正确。"
        "剩余 28 条缺少准确匹配的最终回答，结合其合法候选，该变体最多达到 79/184。全量实测分数待定。本轮新增 DeepSeek 调用为零。\n\n"
        f"[中文报告]({base}{PREFIX}{REPORT}) · [逐例评分]({base}{PREFIX}runs/{FOLDERS[0]}/SCORES.json) · "
        f"[组合消融]({base}{PREFIX}runs/{FOLDERS[1]}/SCORES.json) · [候选上界]({base}{PREFIX}runs/{FOLDERS[2]}/BOUNDS.json)\n\n"
        "τ² 已有同源比较为 114/114 对 113/114，关闭学习的连续对照已核验 97/97。TRAIL-GAIA 既有定位与类别联合分为 22.38996%。"
        f"[上一轮三数据集报告]({base}research_updates/20261116_trail_raw148/reports/CERI_三数据集研究进展_20261118.txt)\n"
    )
    (STAGE/"PR_BODY.txt").write_text(body,encoding="utf-8")
    entries=[dict(path=k,mode="100644",type="blob",content=v) for k,v in sorted(mapping.items())]
    save("TREE_INPUT.json",dict(base_tree=parent_tree["sha"],tree=entries))
    save("EXPECTED.json",dict(parent=PARENT_SHA,base_tree=parent_tree["sha"],
         files={k:blob(v) for k,v in mapping.items()},private_scan_passed=True))
    print(json.dumps(dict(added=len(mapping),parent=PARENT_SHA,private_scan_passed=True)))


def verify():
    expected=load(STAGE/"EXPECTED.json")["files"]
    parent=load(STAGE/"PARENT_TREE.json")
    commit=load(STAGE/"COMMIT.json")
    tree=load(STAGE/"REMOTE_TREE.json")
    pr=load(STAGE/"PR.json")
    assert not parent["truncated"] and not tree["truncated"] and tree["sha"]==commit["tree"]["sha"]
    assert [p["sha"] for p in commit["parents"]]==[PARENT_SHA]
    assert pr["headRefOid"]==commit["sha"] and pr["headRefName"]==BRANCH and pr["baseRefName"]=="main"
    assert pr["isDraft"] and pr["state"]=="OPEN" and pr["url"]==REPO+"/pull/1"
    assert pr["body"].strip().replace("\r\n","\n")==(STAGE/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    def leaves(raw):
        return {v["path"]:(v["mode"],v["type"],v["sha"]) for v in raw["tree"] if v["type"]!="tree"}
    old,new=leaves(parent),leaves(tree)
    assert set(old).isdisjoint(expected) and set(new)==set(old)|set(expected)
    assert all(new[k]==v for k,v in old.items())
    assert all(new[k]==("100644","blob",v) for k,v in expected.items())
    proof=dict(passed=True,commit=commit["sha"],tree=tree["sha"],pr=pr["url"],new_files=len(expected),
               inherited_leaves_unchanged=len(old),parent=PARENT_SHA,branch=BRANCH)
    save("UPLOAD_VERIFIED.json",proof)
    save("NEXT_PUBLISHED.json",dict(**load(PROJECT/NEXT),publication=proof))
    print(json.dumps(proof))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("prepare","verify"))
    a=ap.parse_args()
    (prepare if a.phase=="prepare" else verify)()

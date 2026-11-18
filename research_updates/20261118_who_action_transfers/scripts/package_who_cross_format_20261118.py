"""Prepare and verify an add-only research PR update for the cross-format comparison."""
import argparse
import json
from pathlib import Path
import re

import package_who_source_binding_20261118 as previous

project = previous.PROJECT
stage = project/"reports/github_updates/who_cross_format_20261118"
run = project/"runs/who_cross_format184_20261118_01"
report = project/"reports/WhoWhen_双视图校准与责任裁决_20261118.txt"
note = project/"reports/NEXT_WHO_CROSS_FORMAT_20261118.json"
prior = previous.STAGE
base = "9391a5cf18ba2690582f0f9e41fc4035d2063e04"
load, sha, leaves = previous.load, previous.sha, previous.leaves
old = previous.old


def save(name, data):
    (stage/name).write_bytes((json.dumps(data, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))


def prepare():
    receipt, tree = load(prior/"UPLOAD_VERIFIED.json"), load(prior/"REMOTE_TREE.json")
    assert receipt["passed"] and receipt["commit"] == base and receipt["tree"] == tree["sha"]
    audit, done, scores, protocol = (load(run/n) for n in ("AUDIT.json", "DONE.json", "SCORES.json", "PROTOCOL.json"))
    assert audit["passed"] and done["passed"] and audit["physical_new_calls"] == 0 and audit["full_evaluation_entries"] == 136
    assert done["score_sha256"] == sha(run/"SCORES.json") and scores["audit_sha256"] == done["audit_sha256"] == sha(run/"AUDIT.json")
    assert audit["protocol_sha256"] == sha(run/"PROTOCOL.json") == load(run/"PROTOCOL_FROZEN.json")["sha256"]
    assert audit["predictions_sha256"] == scores["predictions_sha256"] == sha(run/"PREDICTIONS.json")
    for seal in ("PREDICTIONS_FROZEN.json", "STATE_FROZEN.json"):
        assert all(sha(run/f) == h for f,h in load(run/seal).items())
    assert all(sha(project/p) == h for p,h in protocol["code"].items())
    update = load(note)
    assert update["all_joint"] == {a:v["joint"] for a,v in scores["summary"]["all"]["arms"].items()}
    assert update["evaluation_joint"] == {a:v["joint"] for a,v in scores["summary"]["evaluation"]["arms"].items()}
    paths = {Path(__file__).resolve(), report, note, *(project/p for p in protocol["code"])}
    diagnosis = project/"scripts/who_cross_format_20261118/diagnose.py"
    coverage = load(run/"COVERAGE_AFTER_SCORING.json")
    assert coverage["after_score_only"] and coverage["script_sha256"] == sha(diagnosis) and coverage["score_sha256"] == done["score_sha256"]
    paths.add(diagnosis)
    paths.update(run.glob("*.json"))
    paths.update(run.glob("OFFICIAL_*.txt"))
    inherited = leaves(tree)
    entries, added = [], {}
    for path in sorted(paths):
        raw = path.read_bytes()
        body = raw.decode("utf-8")
        if path.suffix == ".json":
            old.prior.previous.check(json.loads(body))
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{24,}|github_pat_[A-Za-z0-9_]{20,}", body)
        dest = old.PREFIX + path.relative_to(project).as_posix()
        blob = old.git_blob(raw)
        if dest in inherited:
            assert inherited[dest] == ("100644", "blob", blob)
        else:
            entries.append(dict(path=dest, mode="100644", type="blob", content=body))
            added[dest] = blob
    stage.mkdir(parents=True, exist_ok=True)
    save("TREE_INPUT.json", dict(base_tree=tree["sha"], tree=entries))
    save("EXPECTED.json", dict(parent=base, base_tree=tree["sha"], files=added))
    root = f"{old.REPO}/blob/{old.BRANCH}/{old.PREFIX}"
    body = update["summary"]+f"\n\n[中文报告]({root}{report.relative_to(project).as_posix()}) · [逐例结果]({root}{run.relative_to(project).as_posix()}/SCORES.json)"
    (stage/"PR_BODY.txt").write_bytes((body+"\n\n"+load(prior/"PR.json")["body"].strip()+"\n").encode("utf-8"))
    print(json.dumps(dict(additions=len(added), committed_parent=base)))


def check_tree():
    new = load(stage/"REMOTE_TREE.json")
    ref = load(stage/"EXPECTED.json")
    old_tree = load(prior/"REMOTE_TREE.json")
    assert ref["parent"] == base and ref["base_tree"] == old_tree["sha"]
    assert load(stage/"TREE_RECEIPT.json")["sha"] == new["sha"]
    before = leaves(old_tree)
    after = {k:("100644", "blob", h) for k,h in ref["files"].items()}
    assert before.keys().isdisjoint(after) and leaves(new) == before | after
    return new["sha"], len(before), len(after)


def commit_input():
    tree, _, _ = check_tree()
    save("COMMIT_INPUT.json", dict(tree=tree, parents=[base], message="Calibrate independent Who&When reads and audit local responsibility comparisons"))


def ref_input():
    tree, _, _ = check_tree()
    commit = load(stage/"COMMIT.json")
    assert commit["tree"]["sha"] == tree and [p["sha"] for p in commit["parents"]] == [base]
    save("REF_INPUT.json", dict(sha=commit["sha"], force=False))


def verify():
    tree, n, added = check_tree()
    commit, pr = load(stage/"COMMIT.json"), load(stage/"PR.json")
    assert commit["tree"]["sha"] == tree and [p["sha"] for p in commit["parents"]] == [base]
    assert pr["headRefOid"] == load(stage/"REF_RECEIPT.json")["object"]["sha"] == commit["sha"]
    assert pr["headRefName"] == old.BRANCH and pr["baseRefName"] == "main" and pr["isDraft"] and pr["state"] == "OPEN"
    assert pr["url"] == old.REPO+"/pull/1" and pr["body"].replace("\r\n", "\n").strip() == (stage/"PR_BODY.txt").read_text(encoding="utf-8").strip()
    result = dict(passed=True, commit=commit["sha"], parent=base, tree=tree, pr=pr["url"], new_files=added, inherited_unchanged=n)
    save("UPLOAD_VERIFIED.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    phases = {"prepare":prepare, "commit_input":commit_input, "ref_input":ref_input, "verify":verify}
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=phases)
    phases[parser.parse_args().phase]()
